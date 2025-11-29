import numpy as np
import random
import math
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from plotly.subplots import make_subplots
import time
import json

class RLAgent:
    """
    Agent Reinforcement Learning pour l'exploration autonome en 3D
    Implémente Q-Learning avec coordination multi-agents et stratégies d'exploration avancées
    """
    
    def __init__(self, agent_id: int, matrix_manager, 
                 learning_rate: float = 0.1, 
                 discount_factor: float = 0.9, 
                 exploration_rate: float = 0.3,
                 exploration_decay: float = 0.995,
                 min_exploration_rate: float = 0.01):
        """
        Initialise l'agent RL
        
        Args:
            agent_id: Identifiant unique de l'agent
            matrix_manager: Référence au gestionnaire de matrice 3D
            learning_rate: Taux d'apprentissage (alpha)
            discount_factor: Facteur d'actualisation (gamma)
            exploration_rate: Taux d'exploration initial (epsilon)
            exploration_decay: Décroissance du taux d'exploration
            min_exploration_rate: Taux d'exploration minimum
        """
        self.agent_id = agent_id
        self.matrix_manager = matrix_manager
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate
        
        # État et position
        self.position = 0  # Position de départ (index)
        self.previous_position = 0
        self.visited_cells = set([0])  # Cellules visitées par cet agent
        
        # Système de mémoire et apprentissage
        self.q_table = defaultdict(lambda: defaultdict(float))  # Table Q: état -> action -> valeur
        self.episode_memory = []  # Mémoire de l'épisode courant
        
        # Historique des performances
        self.reward_history = []
        self.coverage_history = []
        self.position_history = [self.position]
        self.episode_rewards = []
        self.learning_progress = []
        
        # Métriques de performance
        self.steps_taken = 0
        self.episodes_completed = 0
        self.total_reward = 0.0
        self.cells_discovered = 0
        self.unique_cells_discovered = 0
        
        # Stratégies d'exploration
        self.exploration_strategy = "epsilon_greedy"  # "epsilon_greedy", "ucb", "boltzmann"
        self.ucb_c = 2.0  # Paramètre de confiance pour UCB
        self.action_counts = defaultdict(lambda: defaultdict(int))  # Compteur d'actions par état
        
        # Configuration de perception
        self.vision_range = 1
        self.memory_size = 1000  # Taille de la mémoire de replay
        
        print(f"🤖 Agent {agent_id} initialisé - Position: {matrix_manager.index_to_pos(self.position)}")

    def get_state_representation(self) -> str:
        """
        Représentation de l'état actuel pour la Q-table
        État = position + pattern des cases visibles + contexte global
        
        Returns:
            Représentation textuelle unique de l'état
        """
        # Cellules visibles autour de l'agent
        visible_cells = self.matrix_manager.get_visible_cells(self.position, self.vision_range)
        visible_pattern = tuple(self.matrix_manager.grid[cell] for cell in visible_cells)
        
        # Contexte global simplifié (frontières proches)
        frontiers_nearby = len(self.get_nearby_frontiers()) > 0
        
        # État composite
        state_components = [
            f"pos_{self.position}",
            f"vis_{hash(visible_pattern)}",
            f"front_{1 if frontiers_nearby else 0}",
            f"step_{self.steps_taken % 100}"  # Pattern temporel
        ]
        
        return ":".join(state_components)

    def get_nearby_frontiers(self) -> List[int]:
        """
        Trouver les cellules frontières proches de l'agent
        
        Returns:
            Liste des indices des frontières à proximité
        """
        frontiers = self.matrix_manager.find_frontier_cells()
        agent_pos = self.matrix_manager.index_to_pos(self.position)
        
        nearby_frontiers = []
        for frontier in frontiers:
            frontier_pos = self.matrix_manager.index_to_pos(frontier)
            distance = self.calculate_manhattan_distance(agent_pos, frontier_pos)
            if distance <= 3:  # Frontières dans un rayon de 3 cases
                nearby_frontiers.append(frontier)
        
        return nearby_frontiers

    def calculate_manhattan_distance(self, pos1: Tuple[int, int, int], pos2: Tuple[int, int, int]) -> int:
        """Calculer la distance de Manhattan entre deux positions 3D"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1]) + abs(pos1[2] - pos2[2])

    def get_available_actions(self) -> List[int]:
        """
        Obtenir toutes les actions disponibles depuis la position actuelle
        
        Returns:
            Liste des indices des cellules accessibles
        """
        # Obtenir les voisins traversables
        traversable_neighbors = self.matrix_manager.get_traversable_neighbors(self.position)
        
        # Inclure la position actuelle (rester sur place)
        available_actions = traversable_neighbors + [self.position]
        
        # Filtrer les actions qui mènent à des zones déjà très explorées (optimisation)
        filtered_actions = []
        for action in available_actions:
            if self.should_explore_action(action):
                filtered_actions.append(action)
        
        return filtered_actions if filtered_actions else available_actions

    def should_explore_action(self, action: int) -> bool:
        """
        Déterminer si une action mérite d'être explorée
        Évite les zones sur-explorées ou les cul-de-sac
        """
        # Toujours permettre de rester sur place
        if action == self.position:
            return True
        
        # Vérifier si la cellule a été récemment visitée
        if action in self.visited_cells and random.random() < 0.7:
            return False
        
        # Vérifier si c'est un cul-de-sac
        if self.is_dead_end(action):
            return random.random() < 0.3  # 30% de chance d'explorer un cul-de-sac
        
        return True

    def is_dead_end(self, position: int) -> bool:
        """
        Vérifier si une position est un cul-de-sac
        (seulement 1 voisin traversable)
        """
        traversable = self.matrix_manager.get_traversable_neighbors(position)
        return len(traversable) <= 1  # Cul-de-sac si 0 ou 1 voisin

    def choose_action(self) -> int:
        """
        Choisir une action selon la stratégie d'exploration configurée
        
        Returns:
            Index de la cellule cible
        """
        available_actions = self.get_available_actions()
        
        if not available_actions:
            return self.position  # Rester sur place si aucune action disponible
        
        if self.exploration_strategy == "epsilon_greedy":
            return self.epsilon_greedy_action(available_actions)
        elif self.exploration_strategy == "ucb":
            return self.ucb_action(available_actions)
        elif self.exploration_strategy == "boltzmann":
            return self.boltzmann_action(available_actions)
        else:
            return self.epsilon_greedy_action(available_actions)

    def epsilon_greedy_action(self, available_actions: List[int]) -> int:
        """Stratégie epsilon-greedy classique"""
        if random.random() < self.exploration_rate:
            # Exploration: action aléatoire
            return random.choice(available_actions)
        else:
            # Exploitation: meilleure action selon Q-table
            return self.get_best_action(available_actions)

    def ucb_action(self, available_actions: List[int]) -> int:
        """Stratégie Upper Confidence Bound (UCB)"""
        current_state = self.get_state_representation()
        total_actions = sum(self.action_counts[current_state].values())
        
        if total_actions == 0:
            return random.choice(available_actions)
        
        # Calculer les scores UCB pour chaque action
        ucb_scores = []
        for action in available_actions:
            q_value = self.q_table[current_state][action]
            action_count = self.action_counts[current_state][action]
            
            if action_count == 0:
                ucb_score = float('inf')  # Priorité aux actions jamais essayées
            else:
                exploration_bonus = self.ucb_c * math.sqrt(math.log(total_actions) / action_count)
                ucb_score = q_value + exploration_bonus
            
            ucb_scores.append(ucb_score)
        
        # Choisir l'action avec le score UCB le plus élevé
        best_index = np.argmax(ucb_scores)
        return available_actions[best_index]

    def boltzmann_action(self, available_actions: List[int]) -> int:
        """Stratégie Boltzmann (softmax)"""
        current_state = self.get_state_representation()
        temperature = max(0.1, 1.0 - self.episodes_completed * 0.01)  # Température décroissante
        
        # Obtenir les Q-values pour les actions disponibles
        q_values = [self.q_table[current_state][action] for action in available_actions]
        
        # Appliquer softmax
        exp_q = np.exp(np.array(q_values) / temperature)
        probabilities = exp_q / np.sum(exp_q)
        
        # Choisir une action selon la distribution de probabilité
        return np.random.choice(available_actions, p=probabilities)

    def get_best_action(self, available_actions: List[int]) -> int:
        """Obtenir la meilleure action selon la Q-table"""
        current_state = self.get_state_representation()
        
        # Trouver la valeur Q maximale parmi les actions disponibles
        best_value = -float('inf')
        best_actions = []
        
        for action in available_actions:
            q_value = self.q_table[current_state][action]
            if q_value > best_value:
                best_value = q_value
                best_actions = [action]
            elif q_value == best_value:
                best_actions.append(action)
        
        # Choisir aléatoirement parmi les meilleures actions
        return random.choice(best_actions) if best_actions else random.choice(available_actions)

    def calculate_reward(self, old_position: int, new_position: int, action: int) -> float:
        """
        Calculer la récompense pour une transition d'état
        
        Args:
            old_position: Position avant le mouvement
            new_position: Position après le mouvement
            action: Action choisie
            
        Returns:
            Valeur de la récompense
        """
        reward = 0.0
        
        # 📊 RÉCOMPENSES POUR L'EXPLORATION
        
        # Découverte de nouvelles cellules
        old_visible = set(self.matrix_manager.get_visible_cells(old_position, self.vision_range))
        new_visible = set(self.matrix_manager.get_visible_cells(new_position, self.vision_range))
        newly_visible = new_visible - old_visible
        
        # Compter les nouvelles cellules vraiment inconnues
        new_unknown_cells = [cell for cell in newly_visible if self.matrix_manager.grid[cell] == 0]
        
        if new_unknown_cells:
            reward += len(new_unknown_cells) * 10.0  # Grande récompense pour nouvelle découverte
            self.unique_cells_discovered += len(new_unknown_cells)
        
        # Récompense pour exploration de cellules libres
        if self.matrix_manager.grid[new_position] == 1:  # Zone déjà explorée
            reward += 0.5
        elif self.matrix_manager.grid[new_position] == 0:  # Nouvelle zone
            reward += 2.0
            self.cells_discovered += 1
        
        # 🎯 RÉCOMPENSES STRATÉGIQUES
        
        # Exploration des frontières
        if new_position in self.get_nearby_frontiers():
            reward += 5.0
        
        # Exploration verticale (important en 3D)
        old_z = self.matrix_manager.index_to_pos(old_position)[2]
        new_z = self.matrix_manager.index_to_pos(new_position)[2]
        if new_z != old_z:
            reward += 3.0  # Bonus pour changement d'étage
        
        # 📉 PÉNALITÉS
        
        # Pénalité pour rester sur place
        if new_position == old_position:
            reward -= 2.0
        
        # Pénalité pour les mouvements inefficaces
        reward -= 0.2  # Coût de mouvement de base
        
        # Pénalité pour les boucles (revisiter souvent les mêmes cellules)
        if new_position in self.visited_cells:
            visit_count = list(self.visited_cells).count(new_position)
            if visit_count > 2:
                reward -= 1.0 * (visit_count - 2)
        
        # Pénalité pour les culs-de-sac
        if self.is_dead_end(new_position):
            reward -= 1.0
        
        # 🏆 RÉCOMPENSE TERMINALE
        stats = self.matrix_manager.get_exploration_stats()
        if stats['coverage_rate'] >= 0.95:  # Exploration presque complète
            reward += 100.0
        
        return reward

    def update_q_value(self, state: str, action: int, reward: float, next_state: str):
        """
        Mettre à jour la Q-table avec l'équation de Bellman
        
        Args:
            state: État actuel
            action: Action prise
            reward: Récompense obtenue
            next_state: État suivant
        """
        # Meilleure valeur Q future
        next_actions = self.get_available_actions() if next_state else []
        next_q_values = [self.q_table[next_state][a] for a in next_actions] if next_actions else [0]
        max_next_q = max(next_q_values) if next_q_values else 0
        
        # Équation de Bellman
        current_q = self.q_table[state][action]
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        
        # Mettre à jour la Q-table
        self.q_table[state][action] = new_q
        
        # Mettre à jour le compteur d'actions
        self.action_counts[state][action] += 1

    def move(self, new_position: int) -> float:
        """
        Exécuter un mouvement et mettre à jour l'environnement
        
        Args:
            new_position: Nouvelle position de l'agent
            
        Returns:
            Récompense obtenue pour ce mouvement
        """
        old_position = self.position
        
        # Sauvegarder l'état avant le mouvement
        old_state = self.get_state_representation()
        old_stats = self.matrix_manager.get_exploration_stats()
        
        # Mettre à jour la position
        self.position = new_position
        self.previous_position = old_position
        self.position_history.append(new_position)
        self.visited_cells.add(new_position)
        
        # Marquer les cellules visibles comme explorées
        visible_cells = self.matrix_manager.get_visible_cells(new_position, self.vision_range)
        cells_marked = 0
        for cell_index in visible_cells:
            if self.matrix_manager.grid[cell_index] == 0:  # Inconnu
                self.matrix_manager.grid[cell_index] = 1  # Marquer comme exploré
                cells_marked += 1
        
        # Calculer la récompense
        reward = self.calculate_reward(old_position, new_position, new_position)
        self.total_reward += reward
        self.reward_history.append(reward)
        
        # Mettre à jour les statistiques
        self.steps_taken += 1
        current_stats = self.matrix_manager.get_exploration_stats()
        self.coverage_history.append(current_stats['coverage_rate'])
        
        # Obtenir le nouvel état
        new_state = self.get_state_representation()
        
        # Mettre à jour la Q-table
        self.update_q_value(old_state, new_position, reward, new_state)
        
        # Mettre à jour la mémoire de l'épisode
        self.episode_memory.append({
            'state': old_state,
            'action': new_position,
            'reward': reward,
            'next_state': new_state,
            'step': self.steps_taken
        })
        
        return reward

    def train_step(self) -> float:
        """
        Exécuter une étape complète d'entraînement
        
        Returns:
            Récompense obtenue lors de cette étape
        """
        # Choisir et exécuter une action
        action = self.choose_action()
        reward = self.move(action)
        
        return reward

    def end_episode(self):
        """Terminer un épisode d'entraînement et mettre à jour les paramètres"""
        # Mettre à jour le taux d'exploration
        self.exploration_rate = max(
            self.min_exploration_rate, 
            self.exploration_rate * self.exploration_decay
        )
        
        # Enregistrer les performances de l'épisode
        episode_reward = sum([step['reward'] for step in self.episode_memory[-100:]])  # Derniers 100 steps
        self.episode_rewards.append(episode_reward)
        self.episodes_completed += 1
        
        # Calculer le progrès d'apprentissage
        if len(self.episode_rewards) >= 10:
            recent_avg = np.mean(self.episode_rewards[-10:])
            self.learning_progress.append(recent_avg)
        
        # Réinitialiser la mémoire d'épisode
        self.episode_memory = []
        
        print(f"📊 Agent {self.agent_id} - Épisode {self.episodes_completed} terminé - "
              f"Exploration rate: {self.exploration_rate:.3f}")

    def get_performance_metrics(self) -> Dict:
        """
        Obtenir les métriques de performance complètes de l'agent
        
        Returns:
            Dictionnaire contenant toutes les métriques
        """
        stats = self.matrix_manager.get_exploration_stats()
        
        return {
            'agent_id': self.agent_id,
            'total_steps': self.steps_taken,
            'episodes_completed': self.episodes_completed,
            'total_reward': self.total_reward,
            'cells_discovered': self.cells_discovered,
            'unique_cells_discovered': self.unique_cells_discovered,
            'exploration_rate': self.exploration_rate,
            'current_coverage': stats['coverage_rate'],
            'efficiency': self.cells_discovered / max(self.steps_taken, 1),
            'average_reward': np.mean(self.reward_history) if self.reward_history else 0,
            'q_table_size': len(self.q_table),
            'visited_cells_count': len(self.visited_cells),
            'learning_progress': self.learning_progress[-1] if self.learning_progress else 0
        }

    def set_exploration_strategy(self, strategy: str, **kwargs):
        """
        Changer la stratégie d'exploration
        
        Args:
            strategy: Nom de la stratégie ("epsilon_greedy", "ucb", "boltzmann")
            **kwargs: Paramètres supplémentaires pour la stratégie
        """
        valid_strategies = ["epsilon_greedy", "ucb", "boltzmann"]
        if strategy not in valid_strategies:
            print(f"⚠️ Stratégie {strategy} invalide. Utilisation de epsilon_greedy.")
            strategy = "epsilon_greedy"
        
        self.exploration_strategy = strategy
        
        if strategy == "ucb" and 'ucb_c' in kwargs:
            self.ucb_c = kwargs['ucb_c']
        
        print(f"🎯 Agent {self.agent_id} - Stratégie changée: {strategy}")

    def reset_agent(self, new_position: int = None):
        """
        Réinitialiser l'agent pour un nouvel épisode
        
        Args:
            new_position: Nouvelle position de départ (optionnel)
        """
        if new_position is not None:
            self.position = new_position
        else:
            # Position de départ aléatoire parmi les cellules libres
            free_cells = np.where(self.matrix_manager.grid == 1)[0]
            if len(free_cells) > 0:
                self.position = random.choice(free_cells)
        
        self.previous_position = self.position
        self.position_history = [self.position]
        self.visited_cells = set([self.position])
        
        print(f"🔄 Agent {self.agent_id} réinitialisé - Nouvelle position: {self.matrix_manager.index_to_pos(self.position)}")

    def plot_learning_curves(self) -> go.Figure:
        """
        Générer les courbes d'apprentissage de l'agent
        
        Returns:
            Figure Plotly avec les courbes d'apprentissage
        """
        if not self.reward_history:
            return go.Figure()
        
        # Préparer les données
        steps = list(range(len(self.reward_history)))
        
        # Créer un DataFrame pour faciliter l'analyse
        df = pd.DataFrame({
            'Step': steps,
            'Reward': self.reward_history,
            'Coverage': self.coverage_history,
            'MovingAvg_Reward': pd.Series(self.reward_history).rolling(window=50, min_periods=1).mean(),
            'MovingAvg_Coverage': pd.Series(self.coverage_history).rolling(window=50, min_periods=1).mean()
        })
        
        # Créer la figure avec subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Récompenses par Step', 
                'Taux de Couverture',
                'Récompense Moyenne Mobile',
                'Progrès d\'Apprentissage'
            ),
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Graphique 1: Récompenses instantanées
        fig.add_trace(
            go.Scatter(
                x=df['Step'], 
                y=df['Reward'], 
                mode='lines',
                name='Récompense Instantanée',
                line=dict(color='blue', width=1),
                opacity=0.3
            ),
            row=1, col=1
        )
        
        # Graphique 2: Couverture
        fig.add_trace(
            go.Scatter(
                x=df['Step'], 
                y=df['Coverage'], 
                mode='lines',
                name='Taux de Couverture',
                line=dict(color='green', width=2)
            ),
            row=1, col=2
        )
        
        # Graphique 3: Récompense moyenne mobile
        fig.add_trace(
            go.Scatter(
                x=df['Step'], 
                y=df['MovingAvg_Reward'], 
                mode='lines',
                name='Moyenne Mobile (50 steps)',
                line=dict(color='red', width=2)
            ),
            row=2, col=1
        )
        
        # Graphique 4: Progrès d'apprentissage (si disponible)
        if self.learning_progress:
            learning_steps = list(range(len(self.learning_progress)))
            fig.add_trace(
                go.Scatter(
                    x=learning_steps, 
                    y=self.learning_progress, 
                    mode='lines+markers',
                    name='Progrès d\'Apprentissage',
                    line=dict(color='purple', width=2)
                ),
                row=2, col=2
            )
        
        # Mise en page
        fig.update_layout(
            title=f'Courbes d\'Apprentissage - Agent {self.agent_id}',
            height=700,
            showlegend=True,
            template='plotly_white'
        )
        
        # Labels des axes
        fig.update_xaxes(title_text='Steps', row=2, col=1)
        fig.update_xaxes(title_text='Épisodes', row=2, col=2)
        fig.update_yaxes(title_text='Récompense', row=1, col=1)
        fig.update_yaxes(title_text='Taux de Couverture', row=1, col=2)
        fig.update_yaxes(title_text='Récompense Moyenne', row=2, col=1)
        fig.update_yaxes(title_text='Performance', row=2, col=2)
        
        return fig

    def export_q_table(self, filename: str = None):
        """
        Exporter la Q-table en JSON
        
        Args:
            filename: Nom du fichier de sortie
        """
        if filename is None:
            filename = f"q_table_agent_{self.agent_id}_{int(time.time())}.json"
        
        # Convertir la Q-table en format sérialisable
        q_table_serializable = {}
        for state, actions in self.q_table.items():
            q_table_serializable[state] = dict(actions)
        
        export_data = {
            'agent_id': self.agent_id,
            'learning_parameters': {
                'learning_rate': self.learning_rate,
                'discount_factor': self.discount_factor,
                'exploration_rate': self.exploration_rate
            },
            'performance_metrics': self.get_performance_metrics(),
            'q_table': q_table_serializable,
            'export_time': time.time()
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"💾 Q-table exportée: {filename}")
        return filename

    def import_q_table(self, filename: str):
        """
        Importer une Q-table depuis un fichier JSON
        
        Args:
            filename: Nom du fichier à importer
        """
        with open(filename, 'r') as f:
            import_data = json.load(f)
        
        # Reconstruire la Q-table
        self.q_table.clear()
        for state, actions in import_data['q_table'].items():
            for action, value in actions.items():
                self.q_table[state][int(action)] = value
        
        print(f"📁 Q-table importée: {filename}")

    def __str__(self) -> str:
        """Représentation textuelle de l'agent"""
        metrics = self.get_performance_metrics()
        return (f"RLAgent({self.agent_id}) - "
                f"Steps: {metrics['total_steps']} - "
                f"Reward: {metrics['total_reward']:.1f} - "
                f"Cells: {metrics['cells_discovered']}")

    def __repr__(self) -> str:
        return self.__str__()


# Fonctions de test et démonstration
def test_agent_basic():
    """Test basique de l'agent RL"""
    from matrix_3d_manager import Matrix3DManager
    
    print("🧪 Test de l'agent RL...")
    
    # Créer un environnement de test
    matrix = Matrix3DManager(6, 6, 2, obstacle_density=0.1)
    
    # Créer un agent
    agent = RLAgent(1, matrix, learning_rate=0.1, exploration_rate=0.5)
    
    # Exécuter quelques steps d'entraînement
    print("🎓 Début de l'entraînement...")
    for step in range(50):
        reward = agent.train_step()
        
        if step % 10 == 0:
            metrics = agent.get_performance_metrics()
            print(f"Step {step}: Reward={reward:.2f}, "
                  f"Cells={metrics['cells_discovered']}, "
                  f"Coverage={metrics['current_coverage']:.1%}")
    
    # Afficher les performances finales
    final_metrics = agent.get_performance_metrics()
    print(f"\n📊 Performances finales:")
    for key, value in final_metrics.items():
        print(f"  {key}: {value}")

def compare_exploration_strategies():
    """Comparer les différentes stratégies d'exploration"""
    from matrix_3d_manager import Matrix3DManager
    
    print("🔬 Comparaison des stratégies d'exploration...")
    
    strategies = ["epsilon_greedy", "ucb", "boltzmann"]
    results = {}
    
    for strategy in strategies:
        print(f"\n🎯 Test de la stratégie: {strategy}")
        
        matrix = Matrix3DManager(5, 5, 2, obstacle_density=0.1)
        agent = RLAgent(1, matrix, exploration_rate=0.3)
        agent.set_exploration_strategy(strategy)
        
        # Entraînement court
        total_reward = 0
        for step in range(30):
            reward = agent.train_step()
            total_reward += reward
        
        metrics = agent.get_performance_metrics()
        results[strategy] = {
            'total_reward': total_reward,
            'cells_discovered': metrics['cells_discovered'],
            'efficiency': metrics['efficiency']
        }
        
        print(f"  Reward total: {total_reward:.1f}")
        print(f"  Cellules découvertes: {metrics['cells_discovered']}")
        print(f"  Efficacité: {metrics['efficiency']:.2f}")
    
    print(f"\n🏆 Résultats de la comparaison:")
    for strategy, result in results.items():
        print(f"  {strategy}: Reward={result['total_reward']:.1f}, "
              f"Efficiency={result['efficiency']:.2f}")

if __name__ == "__main__":
    print("🤖 Module RLAgent chargé")
    
    # Exécuter les tests
    test_agent_basic()
    
    # Comparer les stratégies (optionnel)
    # compare_exploration_strategies()