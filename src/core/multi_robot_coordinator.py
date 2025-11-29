import redis
import json
import time
import numpy as np
import random
from typing import List, Dict, Set, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from plotly.subplots import make_subplots
from collections import defaultdict, deque
import math

# Import des modules locaux
from src.core.matrix_3d_manager import Matrix3DManager
from src.core.robot_rl_agent import RLAgent

class MultiRobotCoordinator:
    """
    Coordinateur intelligent pour la collaboration multi-robots
    Gère la coordination, l'évitement de collisions et l'optimisation de l'exploration
    """
    
    def __init__(self, matrix_manager: Matrix3DManager, num_agents: int,
                 redis_host: str = 'localhost', redis_port: int = 6379,
                 coordination_strategy: str = "voronoi"):
        """
        Initialise le coordinateur multi-agents
        
        Args:
            matrix_manager: Gestionnaire de la matrice 3D
            num_agents: Nombre d'agents à coordonner
            redis_host: Hôte Redis pour le partage de données
            redis_port: Port Redis
            coordination_strategy: Stratégie de coordination ("voronoi", "auction", "centralized")
        """
        self.matrix_manager = matrix_manager
        self.num_agents = num_agents
        self.coordination_strategy = coordination_strategy
        
        # Initialiser les agents RL
        self.agents = [RLAgent(i, matrix_manager) for i in range(num_agents)]
        
        # Système de communication Redis
        self.redis_enabled = True
        try:
            self.redis_client = redis.Redis(
                host=redis_host, 
                port=redis_port, 
                decode_responses=True,
                socket_connect_timeout=3
            )
            self.redis_client.ping()
            print("✅ Connecté à Redis avec succès")
        except (redis.ConnectionError, redis.TimeoutError):
            print("❌ Redis non disponible, utilisation du mode standalone")
            self.redis_client = None
            self.redis_enabled = False
        
        # Structures de coordination
        self.assigned_zones = {}  # Zones assignées à chaque agent
        self.agent_targets = {}   # Cibles courantes des agents
        self.communication_log = deque(maxlen=1000)  # Historique des communications
        
        # Métriques de coordination
        self.coordination_history = []
        self.performance_history = []
        self.collision_count = 0
        self.redundancy_count = 0
        self.communication_count = 0
        
        # Configuration
        self.coordination_interval = 5  # Steps entre chaque coordination
        self.zone_update_frequency = 10  # Fréquence de mise à jour des zones
        self.emergency_radius = 2  # Rayon pour la détection d'urgence
        
        # Initialisation
        self._initialize_system()
        self._initialize_redis()
        
        print(f"🤝 Coordinateur initialisé avec {num_agents} agents - Stratégie: {coordination_strategy}")

    def _initialize_system(self):
        """Initialiser le système de coordination"""
        # Répartir les agents dans différentes positions de départ
        free_cells = np.where(self.matrix_manager.grid == 1)[0]
        if len(free_cells) >= self.num_agents:
            start_positions = random.sample(list(free_cells), self.num_agents)
            for i, agent in enumerate(self.agents):
                agent.position = start_positions[i]
                agent.visited_cells = set([start_positions[i]])
                print(f"  Agent {agent.agent_id} → Position: {self.matrix_manager.index_to_pos(start_positions[i])}")
        
        # Initialiser les cibles
        for agent in self.agents:
            self.agent_targets[agent.agent_id] = agent.position

    def _initialize_redis(self):
        """Initialiser les structures Redis"""
        if not self.redis_enabled:
            return
            
        try:
            # Nettoyer les données précédentes
            self.redis_client.delete("global:agent_positions")
            self.redis_client.delete("global:explored_cells")
            self.redis_client.delete("global:assigned_targets")
            self.redis_client.delete("global:frontier_cells")
            self.redis_client.delete("global:performance_metrics")
            
            # Initialiser les positions
            for agent in self.agents:
                self.redis_client.hset("global:agent_positions", str(agent.agent_id), agent.position)
                
            print("📡 Redis initialisé avec succès")
        except redis.RedisError as e:
            print(f"❌ Erreur Redis lors de l'initialisation: {e}")
            self.redis_enabled = False

    def update_shared_knowledge(self):
        """
        Mettre à jour la connaissance partagée entre tous les agents
        """
        if self.redis_enabled:
            try:
                # Mettre à jour les positions des agents
                for agent in self.agents:
                    self.redis_client.hset("global:agent_positions", str(agent.agent_id), agent.position)
                
                # Mettre à jour les cellules explorées
                explored_indices = set(np.where(self.matrix_manager.grid == 1)[0])
                for cell_index in explored_indices:
                    self.redis_client.sadd("global:explored_cells", cell_index)
                
                # Mettre à jour les cellules frontières
                frontier_cells = self.matrix_manager.find_frontier_cells()
                self.redis_client.delete("global:frontier_cells")
                for cell in frontier_cells:
                    self.redis_client.sadd("global:frontier_cells", cell)
                
                self.communication_count += 1
                
            except redis.RedisError as e:
                print(f"⚠️ Erreur Redis lors de la mise à jour: {e}")

    def get_shared_explored_cells(self) -> Set[int]:
        """
        Obtenir l'ensemble des cellules explorées par tous les agents
        
        Returns:
            Ensemble des indices des cellules explorées
        """
        if self.redis_enabled:
            try:
                explored = self.redis_client.smembers("global:explored_cells")
                return set(map(int, explored))
            except redis.RedisError:
                return set(np.where(self.matrix_manager.grid == 1)[0])
        else:
            return set(np.where(self.matrix_manager.grid == 1)[0])

    def get_other_agent_positions(self, current_agent_id: int) -> List[int]:
        """
        Obtenir les positions de tous les autres agents
        
        Args:
            current_agent_id: ID de l'agent courant
            
        Returns:
            Liste des positions des autres agents
        """
        if self.redis_enabled:
            try:
                positions = self.redis_client.hgetall("global:agent_positions")
                other_positions = [int(pos) for aid, pos in positions.items() if int(aid) != current_agent_id]
                return other_positions
            except redis.RedisError:
                return [agent.position for agent in self.agents if agent.agent_id != current_agent_id]
        else:
            return [agent.position for agent in self.agents if agent.agent_id != current_agent_id]

    def get_shared_frontier_cells(self) -> Set[int]:
        """
        Obtenir les cellules frontières partagées
        
        Returns:
            Ensemble des cellules frontières
        """
        if self.redis_enabled:
            try:
                frontiers = self.redis_client.smembers("global:frontier_cells")
                return set(map(int, frontiers))
            except redis.RedisError:
                return self.matrix_manager.find_frontier_cells()
        else:
            return self.matrix_manager.find_frontier_cells()

    def coordinate_agents(self) -> Dict[int, int]:
        """
        Coordonner les agents selon la stratégie configurée
        
        Returns:
            Dictionnaire agent_id -> cible assignée
        """
        if self.coordination_strategy == "voronoi":
            return self._voronoi_coordination()
        elif self.coordination_strategy == "auction":
            return self._auction_coordination()
        elif self.coordination_strategy == "centralized":
            return self._centralized_coordination()
        else:
            return self._voronoi_coordination()

    def _voronoi_coordination(self) -> Dict[int, int]:
        """
        Coordination par partition de Voronoi
        Chaque agent explore sa cellule de Voronoi
        """
        agent_positions = {agent.agent_id: agent.position for agent in self.agents}
        frontier_cells = self.get_shared_frontier_cells()
        
        if not frontier_cells:
            # Aucune frontière, exploration aléatoire dans les zones inexplorées
            return self._fallback_exploration()
        
        # Assigner les frontières aux agents les plus proches
        assignments = {}
        available_frontiers = frontier_cells.copy()
        
        for agent in self.agents:
            if not available_frontiers:
                break
                
            # Trouver la frontière la plus proche
            closest_frontier = min(
                available_frontiers,
                key=lambda frontier: self._calculate_distance(agent.position, frontier)
            )
            
            assignments[agent.agent_id] = closest_frontier
            available_frontiers.remove(closest_frontier)
        
        # Pour les agents sans frontière assignée, trouver d'autres cibles
        for agent in self.agents:
            if agent.agent_id not in assignments:
                # Chercher des zones inexplorées dans la zone de Voronoi de l'agent
                voronoi_target = self._find_voronoi_exploration_target(agent.agent_id, agent_positions)
                if voronoi_target:
                    assignments[agent.agent_id] = voronoi_target
                else:
                    # Fallback: exploration aléatoire
                    assignments[agent.agent_id] = self._get_random_exploration_target(agent)
        
        return assignments

    def _auction_coordination(self) -> Dict[int, int]:
        """
        Coordination par système d'enchères
        Les agents enchérissent pour les meilleures cibles
        """
        frontier_cells = list(self.get_shared_frontier_cells())
        
        if not frontier_cells:
            return self._fallback_exploration()
        
        # Phase d'enchères
        auctions = {}
        for frontier in frontier_cells:
            auctions[frontier] = []  # (agent_id, bid)
        
        # Les agents font leurs offres
        for agent in self.agents:
            bids = self._calculate_bids(agent, frontier_cells)
            for frontier, bid in bids.items():
                auctions[frontier].append((agent.agent_id, bid))
        
        # Attribution des cibles
        assignments = {}
        assigned_agents = set()
        
        # Trier les frontières par demande (nombre d'offres)
        frontiers_by_demand = sorted(
            frontier_cells,
            key=lambda f: len(auctions[f]),
            reverse=True
        )
        
        for frontier in frontiers_by_demand:
            if frontier not in auctions or not auctions[frontier]:
                continue
                
            # Trouver la meilleure offre pour cette frontière
            auctions[frontier].sort(key=lambda x: x[1], reverse=True)
            for agent_id, bid in auctions[frontier]:
                if agent_id not in assigned_agents:
                    assignments[agent_id] = frontier
                    assigned_agents.add(agent_id)
                    break
        
        # Assigner des cibles aux agents restants
        for agent in self.agents:
            if agent.agent_id not in assignments:
                assignments[agent.agent_id] = self._get_random_exploration_target(agent)
        
        return assignments

    def _centralized_coordination(self) -> Dict[int, int]:
        """
        Coordination centralisée avec optimisation globale
        """
        frontier_cells = list(self.get_shared_frontier_cells())
        agent_positions = {agent.agent_id: agent.position for agent in self.agents}
        
        if not frontier_cells:
            return self._fallback_exploration()
        
        # Créer une matrice de coûts (agents × frontières)
        cost_matrix = []
        for agent in self.agents:
            agent_costs = []
            for frontier in frontier_cells:
                cost = self._calculate_travel_cost(agent.position, frontier)
                # Pénalité si d'autres agents sont proches de la cible
                proximity_penalty = self._calculate_proximity_penalty(frontier, agent.agent_id, agent_positions)
                total_cost = cost + proximity_penalty
                agent_costs.append(total_cost)
            cost_matrix.append(agent_costs)
        
        # Assignment optimal (algorithme hongrois simplifié)
        assignments = self._hungarian_assignment(cost_matrix, frontier_cells)
        
        return assignments

    def _calculate_bids(self, agent: RLAgent, frontier_cells: List[int]) -> Dict[int, float]:
        """
        Calculer les offres d'un agent pour différentes frontières
        
        Args:
            agent: Agent faisant les offres
            frontier_cells: Liste des frontières disponibles
            
        Returns:
            Dictionnaire frontier -> valeur de l'offre
        """
        bids = {}
        current_pos = agent.position
        
        for frontier in frontier_cells:
            # Coût de déplacement
            travel_cost = self._calculate_travel_cost(current_pos, frontier)
            
            # Valeur de la frontière (taille de la zone inexplorée autour)
            frontier_value = self._calculate_frontier_value(frontier)
            
            # Historique de l'agent (éviter les zones récemment visitées)
            recency_penalty = self._calculate_recency_penalty(frontier, agent)
            
            # Offre finale
            bid = frontier_value - travel_cost - recency_penalty
            bids[frontier] = max(0, bid)
        
        return bids

    def _calculate_travel_cost(self, start: int, end: int) -> float:
        """Calculer le coût de déplacement entre deux positions"""
        pos1 = self.matrix_manager.index_to_pos(start)
        pos2 = self.matrix_manager.index_to_pos(end)
        distance = abs(pos1[0]-pos2[0]) + abs(pos1[1]-pos2[1]) + abs(pos1[2]-pos2[2])
        return distance * 0.1  # Coût par unité de distance

    def _calculate_frontier_value(self, frontier: int) -> float:
        """Calculer la valeur d'une cellule frontière"""
        # Nombre de cellules inconnues adjacentes
        neighbors = self.matrix_manager.get_neighbors(frontier)
        unknown_neighbors = sum(1 for n in neighbors if self.matrix_manager.grid[n] == 0)
        
        # Taille de la zone inexplorée connectée
        cluster_size = self._explore_unknown_cluster(frontier)
        
        return unknown_neighbors * 2.0 + cluster_size * 0.5

    def _calculate_proximity_penalty(self, target: int, agent_id: int, agent_positions: Dict[int, int]) -> float:
        """Calculer une pénalité si d'autres agents sont proches de la cible"""
        penalty = 0.0
        target_pos = self.matrix_manager.index_to_pos(target)
        
        for other_id, other_pos in agent_positions.items():
            if other_id == agent_id:
                continue
                
            other_pos_3d = self.matrix_manager.index_to_pos(other_pos)
            distance = self._calculate_manhattan_distance(target_pos, other_pos_3d)
            
            if distance < 3:  # Si un autre agent est très proche
                penalty += (3 - distance) * 2.0
        
        return penalty

    def _calculate_recency_penalty(self, cell: int, agent: RLAgent) -> float:
        """Pénalité pour les cellules récemment visitées"""
        if cell in agent.visited_cells:
            # Compter combien de fois visitée récemment
            visit_count = list(agent.visited_cells).count(cell)
            return visit_count * 5.0
        return 0.0

    def _explore_unknown_cluster(self, start: int, max_size: int = 20) -> int:
        """Explorer un amas de cellules inconnues connectées"""
        visited = set()
        queue = deque([start])
        cluster_size = 0
        
        while queue and cluster_size < max_size:
            current = queue.popleft()
            if current in visited:
                continue
                
            visited.add(current)
            if self.matrix_manager.grid[current] == 0:  # Inconnu
                cluster_size += 1
                
                # Ajouter les voisins inconnus
                neighbors = self.matrix_manager.get_neighbors(current)
                for neighbor in neighbors:
                    if self.matrix_manager.grid[neighbor] == 0 and neighbor not in visited:
                        queue.append(neighbor)
        
        return cluster_size

    def _hungarian_assignment(self, cost_matrix: List[List[float]], frontier_cells: List[int]) -> Dict[int, int]:
        """
        Assignment optimal simplifié (algorithme hongrois)
        """
        num_agents = len(self.agents)
        num_frontiers = len(frontier_cells)
        
        assignments = {}
        
        if num_agents <= num_frontiers:
            # Assignment 1:1
            for i, agent in enumerate(self.agents):
                if i < num_frontiers:
                    assignments[agent.agent_id] = frontier_cells[i]
                else:
                    assignments[agent.agent_id] = self._get_random_exploration_target(agent)
        else:
            # Plus d'agents que de frontières, certains agents explorent aléatoirement
            for i, agent in enumerate(self.agents):
                if i < num_frontiers:
                    assignments[agent.agent_id] = frontier_cells[i]
                else:
                    assignments[agent.agent_id] = self._get_random_exploration_target(agent)
        
        return assignments

    def _find_voronoi_exploration_target(self, agent_id: int, agent_positions: Dict[int, int]) -> Optional[int]:
        """Trouver une cible d'exploration dans la cellule de Voronoi de l'agent"""
        # Trouver les cellules inconnues les plus proches de cet agent
        unknown_cells = np.where(self.matrix_manager.grid == 0)[0]
        
        if len(unknown_cells) == 0:
            return None
        
        # Filtrer les cellules qui sont plus proches de cet agent que des autres
        agent_pos = agent_positions[agent_id]
        candidate_cells = []
        
        for cell in unknown_cells:
            distance_to_agent = self._calculate_distance(agent_pos, cell)
            
            # Vérifier si cette cellule est plus proche de cet agent que des autres
            is_closest = True
            for other_id, other_pos in agent_positions.items():
                if other_id == agent_id:
                    continue
                distance_to_other = self._calculate_distance(other_pos, cell)
                if distance_to_other < distance_to_agent:
                    is_closest = False
                    break
            
            if is_closest:
                candidate_cells.append((cell, distance_to_agent))
        
        if candidate_cells:
            # Choisir la cellule inconnue la plus proche
            candidate_cells.sort(key=lambda x: x[1])
            return candidate_cells[0][0]
        
        return None

    def _get_random_exploration_target(self, agent: RLAgent) -> int:
        """Obtenir une cible d'exploration aléatoire"""
        available_actions = agent.get_available_actions()
        if available_actions:
            return random.choice(available_actions)
        return agent.position

    def _fallback_exploration(self) -> Dict[int, int]:
        """Stratégie de repli quand il n'y a pas de frontières"""
        assignments = {}
        for agent in self.agents:
            # Essayer de trouver des zones inexplorées
            unknown_nearby = self._find_nearby_unknown(agent.position)
            if unknown_nearby:
                assignments[agent.agent_id] = unknown_nearby
            else:
                # Exploration aléatoire
                assignments[agent.agent_id] = self._get_random_exploration_target(agent)
        
        return assignments

    def _find_nearby_unknown(self, position: int, radius: int = 5) -> Optional[int]:
        """Trouver une cellule inconnue à proximité"""
        pos_3d = self.matrix_manager.index_to_pos(position)
        
        for distance in range(1, radius + 1):
            for dx in range(-distance, distance + 1):
                for dy in range(-distance, distance + 1):
                    for dz in range(-distance, distance + 1):
                        if abs(dx) + abs(dy) + abs(dz) != distance:
                            continue
                            
                        new_x, new_y, new_z = pos_3d[0] + dx, pos_3d[1] + dy, pos_3d[2] + dz
                        if self.matrix_manager.is_valid_position(new_x, new_y, new_z):
                            cell_index = self.matrix_manager.pos_to_index(new_x, new_y, new_z)
                            if self.matrix_manager.grid[cell_index] == 0:  # Inconnu
                                return cell_index
        
        return None

    def avoid_collisions(self, proposed_targets: Dict[int, int]) -> Dict[int, int]:
        """
        Éviter les collisions entre agents en ajustant les cibles proposées
        
        Args:
            proposed_targets: Cibles proposées pour chaque agent
            
        Returns:
            Cibles ajustées pour éviter les collisions
        """
        safe_targets = proposed_targets.copy()
        collision_detected = True
        max_iterations = 10
        iteration = 0
        
        while collision_detected and iteration < max_iterations:
            collision_detected = False
            used_positions = set()
            
            # Premier passage: vérifier les conflits
            for agent_id, target in safe_targets.items():
                if target in used_positions:
                    collision_detected = True
                    # Trouver une alternative pour cet agent
                    agent = self.agents[agent_id]
                    alternatives = self._find_alternative_target(agent, target, used_positions)
                    if alternatives:
                        safe_targets[agent_id] = alternatives[0]
                        used_positions.add(alternatives[0])
                    else:
                        # Rester sur place en dernier recours
                        safe_targets[agent_id] = agent.position
                        used_positions.add(agent.position)
                else:
                    used_positions.add(target)
            
            iteration += 1
        
        # Compter les collisions résiduelles
        final_positions = list(safe_targets.values())
        if len(final_positions) != len(set(final_positions)):
            self.collision_count += 1
        
        return safe_targets

    def _find_alternative_target(self, agent: RLAgent, original_target: int, 
                               excluded_positions: Set[int]) -> List[int]:
        """Trouver des cibles alternatives pour éviter les collisions"""
        available_actions = agent.get_available_actions()
        
        # Filtrer les positions exclues
        alternatives = [action for action in available_actions if action not in excluded_positions]
        
        if not alternatives:
            # Essayer les voisins de la cible originale
            neighbors = self.matrix_manager.get_traversable_neighbors(original_target)
            alternatives = [n for n in neighbors if n not in excluded_positions]
        
        # Trier par proximité à la cible originale
        alternatives.sort(key=lambda x: self._calculate_distance(original_target, x))
        
        return alternatives

    def _calculate_distance(self, pos1: int, pos2: int) -> float:
        """Calculer la distance entre deux positions (indices)"""
        coord1 = self.matrix_manager.index_to_pos(pos1)
        coord2 = self.matrix_manager.index_to_pos(pos2)
        return self._calculate_manhattan_distance(coord1, coord2)

    def _calculate_manhattan_distance(self, pos1: Tuple[int, int, int], pos2: Tuple[int, int, int]) -> int:
        """Calculer la distance de Manhattan 3D"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1]) + abs(pos1[2] - pos2[2])

    def run_coordinated_step(self) -> Dict:
        """
        Exécuter une étape coordonnée pour tous les agents
        
        Returns:
            Dictionnaire avec les résultats de l'étape
        """
        # Mettre à jour la connaissance partagée
        self.update_shared_knowledge()
        
        # Coordonner les agents (tous les N steps)
        if self.steps_taken % self.coordination_interval == 0:
            proposed_targets = self.coordinate_agents()
            safe_targets = self.avoid_collisions(proposed_targets)
            self.agent_targets.update(safe_targets)
        
        # Exécuter les actions pour chaque agent
        step_rewards = {}
        for agent in self.agents:
            target_position = self.agent_targets.get(agent.agent_id, agent.position)
            
            # Forcer le mouvement vers la cible (simplifié)
            # En pratique, l'agent utiliserait son RL pour atteindre la cible
            reward = agent.move(target_position)
            step_rewards[agent.agent_id] = reward
        
        self.steps_taken += 1
        
        # Calculer les métriques de coordination
        coordination_metrics = self._calculate_coordination_metrics()
        self.coordination_history.append(coordination_metrics)
        
        # Log de communication
        self.communication_log.append({
            'timestamp': time.time(),
            'step': self.steps_taken,
            'agent_targets': self.agent_targets.copy(),
            'coordination_metrics': coordination_metrics
        })
        
        return {
            'rewards': step_rewards,
            'coordination_metrics': coordination_metrics,
            'global_coverage': self.matrix_manager.get_exploration_stats()['coverage_rate'],
            'agent_targets': self.agent_targets
        }

    def _calculate_coordination_metrics(self) -> Dict:
        """Calculer les métriques de performance de la coordination"""
        # Éviter les redondances
        total_explored = len(self.get_shared_explored_cells())
        individual_explored = sum(len(agent.visited_cells) for agent in self.agents)
        redundancy = max(0, individual_explored - total_explored)
        
        if redundancy > 0:
            self.redundancy_count += 1
        
        # Distance moyenne entre agents
        agent_positions = [agent.position for agent in self.agents]
        avg_distance = 0
        count = 0
        for i in range(len(agent_positions)):
            for j in range(i + 1, len(agent_positions)):
                avg_distance += self._calculate_distance(agent_positions[i], agent_positions[j])
                count += 1
        avg_distance = avg_distance / count if count > 0 else 0
        
        # Équilibre de charge (répartition du travail)
        exploration_counts = [len(agent.visited_cells) for agent in self.agents]
        load_balance = np.std(exploration_counts) if exploration_counts else 0
        
        # Efficacité de coordination
        coverage_efficiency = total_explored / (individual_explored + 1e-6)
        
        return {
            'redundancy': redundancy,
            'average_inter_agent_distance': avg_distance,
            'coverage_efficiency': coverage_efficiency,
            'load_balance': load_balance,
            'collision_count': self.collision_count,
            'communication_count': self.communication_count
        }

    def train(self, num_episodes: int = 100, steps_per_episode: int = 50) -> Dict:
        """
        Entraînement complet du système multi-agents
        
        Args:
            num_episodes: Nombre d'épisodes d'entraînement
            steps_per_episode: Nombre de steps par épisode
            
        Returns:
            Résultats de l'entraînement
        """
        print(f"🚀 Début de l'entraînement multi-agents ({num_episodes} épisodes)")
        
        episode_rewards = []
        episode_coverages = []
        coordination_efficiencies = []
        
        for episode in range(num_episodes):
            episode_reward = 0
            episode_start_coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
            
            # Réinitialiser les positions des agents
            self._initialize_system()
            
            for step in range(steps_per_episode):
                step_result = self.run_coordinated_step()
                episode_reward += sum(step_result['rewards'].values())
                
                # Arrêter si exploration complète
                if self.matrix_manager.get_exploration_stats()['coverage_rate'] >= 0.95:
                    break
            
            # Fin d'épisode pour chaque agent
            for agent in self.agents:
                agent.end_episode()
            
            episode_end_coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
            coverage_gain = episode_end_coverage - episode_start_coverage
            
            episode_rewards.append(episode_reward)
            episode_coverages.append(episode_end_coverage)
            
            # Métriques de coordination de l'épisode
            if self.coordination_history:
                final_coordination = self.coordination_history[-1]
                coordination_efficiencies.append(final_coordination['coverage_efficiency'])
            
            if episode % 10 == 0:
                coord_metrics = self.coordination_history[-1] if self.coordination_history else {}
                print(f"Épisode {episode}: Reward={episode_reward:.1f}, "
                      f"Couverture={episode_end_coverage:.1%}, "
                      f"Efficacité={coord_metrics.get('coverage_efficiency', 0):.3f}, "
                      f"Redondance={coord_metrics.get('redundancy', 0)}")
        
        final_results = {
            'episode_rewards': episode_rewards,
            'episode_coverages': episode_coverages,
            'coordination_efficiencies': coordination_efficiencies,
            'final_coordination_metrics': self.coordination_history[-1] if self.coordination_history else {},
            'agent_performances': [agent.get_performance_metrics() for agent in self.agents]
        }
        
        print(f"\n🏁 Entraînement terminé - Couverture finale: {episode_coverages[-1]:.1%}")
        return final_results

    def plot_coordination_analysis(self) -> go.Figure:
        """Analyser visuellement la coordination des agents"""
        if not self.coordination_history:
            return go.Figure()
        
        # Préparer les données
        df = pd.DataFrame(self.coordination_history)
        df['Step'] = range(len(df))
        
        # Créer la figure avec subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Redondance des Explorations', 
                'Distance Moyenne entre Agents',
                'Efficacité de Coordination',
                'Équilibre de Charge',
                'Nombre de Collisions',
                'Communication et Coordination'
            ),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # Graphique 1: Redondance
        fig.add_trace(
            go.Scatter(
                x=df['Step'], y=df['redundancy'], 
                mode='lines', name='Redondance',
                line=dict(color='red', width=2)
            ),
            row=1, col=1
        )
        
        # Graphique 2: Distance moyenne
        fig.add_trace(
            go.Scatter(
                x=df['Step'], y=df['average_inter_agent_distance'], 
                mode='lines', name='Distance Moyenne',
                line=dict(color='blue', width=2)
            ),
            row=1, col=2
        )
        
        # Graphique 3: Efficacité
        fig.add_trace(
            go.Scatter(
                x=df['Step'], y=df['coverage_efficiency'], 
                mode='lines', name='Efficacité',
                line=dict(color='green', width=2)
            ),
            row=2, col=1
        )
        
        # Graphique 4: Équilibre de charge
        fig.add_trace(
            go.Scatter(
                x=df['Step'], y=df['load_balance'], 
                mode='lines', name='Équilibre',
                line=dict(color='orange', width=2)
            ),
            row=2, col=2
        )
        
        # Graphique 5: Collisions
        collision_cumulative = df['collision_count'].cumsum()
        fig.add_trace(
            go.Scatter(
                x=df['Step'], y=collision_cumulative, 
                mode='lines', name='Collisions Cumulées',
                line=dict(color='purple', width=2)
            ),
            row=3, col=1
        )
        
        # Graphique 6: Communication
        fig.add_trace(
            go.Scatter(
                x=df['Step'], y=df['communication_count'], 
                mode='lines', name='Communications',
                line=dict(color='brown', width=2)
            ),
            row=3, col=2
        )
        
        # Mise en page
        fig.update_layout(
            title=f'Analyse de la Coordination Multi-Agents - Stratégie: {self.coordination_strategy}',
            height=900,
            showlegend=True,
            template='plotly_white'
        )
        
        return fig

    def get_system_metrics(self) -> Dict:
        """Obtenir les métriques complètes du système"""
        coordination_metrics = self._calculate_coordination_metrics()
        agent_metrics = [agent.get_performance_metrics() for agent in self.agents]
        exploration_stats = self.matrix_manager.get_exploration_stats()
        
        return {
            'system': {
                'num_agents': self.num_agents,
                'total_steps': self.steps_taken,
                'coordination_strategy': self.coordination_strategy,
                'redis_enabled': self.redis_enabled,
                'total_communications': self.communication_count
            },
            'coordination': coordination_metrics,
            'exploration': exploration_stats,
            'agents': agent_metrics
        }

    def set_coordination_strategy(self, strategy: str):
        """Changer la stratégie de coordination"""
        valid_strategies = ["voronoi", "auction", "centralized"]
        if strategy not in valid_strategies:
            print(f"⚠️ Stratégie {strategy} invalide. Utilisation de voronoi.")
            strategy = "voronoi"
        
        self.coordination_strategy = strategy
        print(f"🔄 Stratégie de coordination changée: {strategy}")

    def emergency_stop(self):
        """Arrêt d'urgence - tous les agents s'arrêtent"""
        for agent in self.agents:
            self.agent_targets[agent.agent_id] = agent.position
        print("🛑 Arrêt d'urgence - Tous les agents immobilisés")

    def __str__(self) -> str:
        """Représentation textuelle du coordinateur"""
        metrics = self.get_system_metrics()
        return (f"MultiRobotCoordinator({self.num_agents} agents) - "
                f"Stratégie: {self.coordination_strategy} - "
                f"Couverture: {metrics['exploration']['coverage_rate']:.1%}")

    def __repr__(self) -> str:
        return self.__str__()


# Tests et démonstrations
def test_coordination_basic():
    """Test basique de la coordination"""
    from matrix_3d_manager import Matrix3DManager
    
    print("🧪 Test de coordination multi-agents...")
    
    # Créer l'environnement
    matrix = Matrix3DManager(8, 8, 2, obstacle_density=0.1)
    
    # Créer le coordinateur avec 3 agents
    coordinator = MultiRobotCoordinator(matrix, num_agents=3, coordination_strategy="voronoi")
    
    # Test de coordination
    print("🤝 Test de coordination...")
    for step in range(20):
        result = coordinator.run_coordinated_step()
        
        if step % 5 == 0:
            coverage = matrix.get_exploration_stats()['coverage_rate']
            coord_metrics = result['coordination_metrics']
            print(f"Step {step}: Couverture={coverage:.1%}, "
                  f"Efficacité={coord_metrics['coverage_efficiency']:.3f}")
    
    # Afficher les métriques finales
    system_metrics = coordinator.get_system_metrics()
    print(f"\n📊 Métriques système finales:")
    for key, value in system_metrics['coordination'].items():
        print(f"  {key}: {value}")

def compare_coordination_strategies():
    """Comparer les différentes stratégies de coordination"""
    from matrix_3d_manager import Matrix3DManager
    
    print("🔬 Comparaison des stratégies de coordination...")
    
    strategies = ["voronoi", "auction", "centralized"]
    results = {}
    
    for strategy in strategies:
        print(f"\n🎯 Test de la stratégie: {strategy}")
        
        matrix = Matrix3DManager(6, 6, 2, obstacle_density=0.1)
        coordinator = MultiRobotCoordinator(matrix, num_agents=3, coordination_strategy=strategy)
        
        # Entraînement court
        final_results = coordinator.train(num_episodes=5, steps_per_episode=30)
        
        results[strategy] = {
            'final_coverage': final_results['episode_coverages'][-1],
            'avg_efficiency': np.mean(final_results['coordination_efficiencies']),
            'final_reward': final_results['episode_rewards'][-1]
        }
        
        print(f"  Couverture finale: {results[strategy]['final_coverage']:.1%}")
        print(f"  Efficacité moyenne: {results[strategy]['avg_efficiency']:.3f}")
    
    print(f"\n🏆 Résultats de la comparaison:")
    for strategy, result in results.items():
        print(f"  {strategy}: Couverture={result['final_coverage']:.1%}, "
              f"Efficacité={result['avg_efficiency']:.3f}")

if __name__ == "__main__":
    print("🤝 Module MultiRobotCoordinator chargé")
    
    # Exécuter les tests
    test_coordination_basic()
    
    # Comparer les stratégies (optionnel)
    # compare_coordination_strategies()