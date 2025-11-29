#!/usr/bin/env python3
"""
Script principal pour le système d'exploration 3D multi-agents
Point d'entrée unique avec interface en ligne de commande complète
"""

import argparse
import sys
import os
import time
import json
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import warnings

# Configuration des warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Ajouter le chemin src pour les imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import des modules locaux
from core.matrix_3d_manager import Matrix3DManager
from core.robot_rl_agent import RLAgent
from core.multi_robot_coordinator import MultiRobotCoordinator
from visualization.realtime_3d_viewer import RealTime3DViewer
from visualization.metrics_dashboard import MetricsDashboard
from database.mongo_connector import MongoDBConnector, get_mongo_connector
from database.data_models import (
    ExplorationSession, Matrix3DConfig, RLAgentConfig, MultiAgentConfig,
    TrainingConfig, RewardConfig, ExplorationStatus, CoordinationStrategy,
    create_default_config, validate_config
)

class ExplorationSystem:
    """
    Système complet d'exploration 3D multi-agents
    Classe principale qui orchestre tous les composants
    """
    
    def __init__(self, config_file: str = None):
        """
        Initialise le système d'exploration
        
        Args:
            config_file: Chemin vers le fichier de configuration (optionnel)
        """
        self.config = self._load_config(config_file)
        self.session_id = None
        self.start_time = None
        
        # Composants principaux
        self.matrix_manager = None
        self.coordinator = None
        self.viewer = None
        self.dashboard = None
        self.mongo_connector = None
        
        # État du système
        self.is_running = False
        self.current_episode = 0
        self.current_step = 0
        
        # Configuration du logging
        self._setup_logging()
        
        print("🚀 Système d'exploration 3D initialisé")

    def _load_config(self, config_file: str = None) -> Dict[str, Any]:
        """
        Charger la configuration depuis un fichier ou utiliser les valeurs par défaut
        
        Args:
            config_file: Chemin vers le fichier de configuration
            
        Returns:
            Configuration complète
        """
        if config_file and os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    user_config = json.load(f)
                
                # Valider la configuration
                errors = validate_config(user_config)
                if errors:
                    print("❌ Erreurs de configuration:")
                    for error in errors:
                        print(f"  - {error}")
                    sys.exit(1)
                
                print(f"✅ Configuration chargée: {config_file}")
                return user_config
                
            except Exception as e:
                print(f"❌ Erreur lecture configuration: {e}")
                sys.exit(1)
        else:
            if config_file:
                print(f"⚠️ Fichier {config_file} non trouvé, utilisation configuration par défaut")
            
            default_config = create_default_config()
            print("✅ Configuration par défaut chargée")
            return default_config

    def _setup_logging(self):
        """Configurer le système de logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('exploration_system.log')
            ]
        )
        
        self.logger = logging.getLogger("ExplorationSystem")

    def initialize_components(self):
        """Initialiser tous les composants du système"""
        try:
            print("🔄 Initialisation des composants...")
            
            # 1. Gestionnaire de matrice 3D
            env_config = self.config['environment']
            self.matrix_manager = Matrix3DManager(
                width=env_config['width'],
                height=env_config['height'],
                depth=env_config['depth'],
                obstacle_density=env_config['obstacle_density']
            )
            
            # 2. Connecteur MongoDB
            if self.config['database']['enabled']:
                self.mongo_connector = get_mongo_connector(
                    connection_string=self.config['database']['connection_string'],
                    db_name=self.config['database']['database_name']
                )
            
            # 3. Coordinateur multi-agents
            multi_agent_config = self.config['multi_agent']
            self.coordinator = MultiRobotCoordinator(
                matrix_manager=self.matrix_manager,
                num_agents=multi_agent_config['num_agents'],
                coordination_strategy=multi_agent_config['coordination_strategy']
            )
            
            # 4. Configurer les agents RL
            self._configure_agents()
            
            # 5. Visualisateur 3D
            self.viewer = RealTime3DViewer(self.matrix_manager)
            
            # 6. Dashboard des métriques
            if self.config['visualization']['enabled']:
                self.dashboard = MetricsDashboard(
                    matrix_manager=self.matrix_manager,
                    coordinator=self.coordinator,
                    mongo_connector=self.mongo_connector,
                    title="Exploration 3D Multi-Agents"
                )
            
            print("✅ Tous les composants initialisés")
            
        except Exception as e:
            print(f"❌ Erreur initialisation composants: {e}")
            raise

    def _configure_agents(self):
        """Configurer les agents RL selon la configuration"""
        agents_config = self.config['agents']
        
        for i, agent_config in enumerate(agents_config):
            if i < len(self.coordinator.agents):
                agent = self.coordinator.agents[i]
                
                # Mettre à jour les paramètres RL
                agent.learning_rate = agent_config['learning_rate']
                agent.discount_factor = agent_config['discount_factor']
                agent.exploration_rate = agent_config['exploration_rate']
                agent.exploration_decay = agent_config['exploration_decay']
                agent.min_exploration_rate = agent_config['min_exploration_rate']
                
                # Configurer la stratégie d'exploration
                if 'exploration_strategy' in agent_config:
                    agent.set_exploration_strategy(agent_config['exploration_strategy'])
                
                self.logger.info(f"🤖 Agent {i} configuré: LR={agent.learning_rate}, ε={agent.exploration_rate}")

    def start_session(self, session_name: str = None):
        """
        Démarrer une nouvelle session d'exploration
        
        Args:
            session_name: Nom de la session (optionnel)
        """
        if self.is_running:
            print("⚠️ Session déjà en cours")
            return
        
        self.start_time = time.time()
        self.session_id = session_name or f"session_{int(self.start_time)}"
        self.is_running = True
        
        # Sauvegarder la session dans MongoDB
        if self.mongo_connector and self.mongo_connector.is_connected:
            session_data = self._create_session_data()
            saved_id = self.mongo_connector.save_exploration_session(session_data)
            if saved_id:
                self.session_id = saved_id
        
        print(f"🎬 Début de session: {self.session_id}")
        self.logger.info(f"Session {self.session_id} démarrée")

    def _create_session_data(self) -> Dict[str, Any]:
        """Créer les données de session pour la sauvegarde"""
        return {
            'environment': self.config['environment'],
            'agents': self.config['agents'],
            'multi_agent': self.config['multi_agent'],
            'training': self.config['training'],
            'reward': self.config['reward'],
            'coordination_strategy': self.config['multi_agent']['coordination_strategy'],
            'initial_state': self.matrix_manager.get_exploration_stats(),
            'final_state': self.matrix_manager.get_exploration_stats(),  # Sera mis à jour
            'performance_metrics': {},
            'duration': 0,
            'total_steps': 0,
            'final_coverage': 0,
            'status': 'running',
            'metadata': {
                'session_id': self.session_id,
                'start_time': self.start_time,
                'config_source': 'main.py'
            }
        }

    def run_training(self, num_episodes: int = None, steps_per_episode: int = None):
        """
        Exécuter l'entraînement complet
        
        Args:
            num_episodes: Nombre d'épisodes (priorité sur la config)
            steps_per_episode: Steps par épisode (priorité sur la config)
        """
        if not self.is_running:
            self.start_session()
        
        training_config = self.config['training']
        episodes = num_episodes or training_config['num_episodes']
        steps = steps_per_episode or training_config['steps_per_episode']
        target_coverage = training_config['target_coverage']
        
        print(f"🎓 Début entraînement: {episodes} épisodes, {steps} steps/épisode")
        
        episode_rewards = []
        episode_coverages = []
        
        for episode in range(episodes):
            self.current_episode = episode
            episode_reward = self._run_episode(steps, episode)
            
            # Statistiques de l'épisode
            coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
            episode_rewards.append(episode_reward)
            episode_coverages.append(coverage)
            
            # Sauvegarder les métriques
            self._save_episode_metrics(episode, episode_reward, coverage)
            
            # Log de progression
            if episode % 10 == 0 or episode == episodes - 1:
                print(f"📊 Épisode {episode}: Reward={episode_reward:.1f}, Couverture={coverage:.1%}")
            
            # Arrêt anticipé si objectif atteint
            if coverage >= target_coverage and training_config['early_stopping']:
                print(f"🎯 Objectif atteint à l'épisode {episode}! Couverture: {coverage:.1%}")
                break
            
            # Réinitialiser pour le prochain épisode (mais garder la connaissance)
            self.coordinator._initialize_system()
        
        # Finaliser la session
        self._finalize_session(episode_rewards, episode_coverages)
        
        return {
            'episode_rewards': episode_rewards,
            'episode_coverages': episode_coverages,
            'final_coverage': episode_coverages[-1] if episode_coverages else 0
        }

    def _run_episode(self, steps: int, episode_num: int) -> float:
        """
        Exécuter un épisode d'entraînement
        
        Args:
            steps: Nombre de steps dans l'épisode
            episode_num: Numéro de l'épisode
            
        Returns:
            Récompense totale de l'épisode
        """
        episode_reward = 0
        
        for step in range(steps):
            self.current_step = step
            
            # Exécuter un step coordonné
            step_result = self.coordinator.run_coordinated_step()
            episode_reward += sum(step_result['rewards'].values())
            
            # Mettre à jour la visualisation (si activée)
            if self.config['visualization']['enabled'] and step % 10 == 0:
                self._update_visualization()
            
            # Sauvegarder les métriques du step
            if step % self.config['database']['save_interval'] == 0:
                self._save_step_metrics(step, step_result)
            
            # Vérifier la couverture pour arrêt anticipé
            coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
            if coverage >= 0.95:  # Couverture presque complète
                break
        
        # Finaliser l'épisode pour chaque agent
        for agent in self.coordinator.agents:
            agent.end_episode()
        
        return episode_reward

    def run_demo(self, steps: int = 100):
        """
        Exécuter une démonstration interactive
        
        Args:
            steps: Nombre de steps à exécuter
        """
        if not self.is_running:
            self.start_session("demo_session")
        
        print(f"🎮 Démonstration interactive: {steps} steps")
        
        # Démarrer la visualisation temps-réel
        if self.viewer:
            self.viewer.start_realtime_updates(self.coordinator)
        
        # Démarrer le dashboard
        if self.dashboard:
            print("📊 Lancement du dashboard...")
            # Lancer le dashboard dans un thread séparé
            import threading
            dashboard_thread = threading.Thread(
                target=self.dashboard.run,
                kwargs={'debug': False, 'port': 8050},
                daemon=True
            )
            dashboard_thread.start()
            time.sleep(2)  # Laisser le temps au dashboard de démarrer
        
        # Exécuter la démonstration
        try:
            for step in range(steps):
                self.current_step = step
                
                # Exécuter un step
                step_result = self.coordinator.run_coordinated_step()
                coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
                
                # Afficher la progression
                if step % 10 == 0:
                    print(f"📍 Step {step}: Couverture={coverage:.1%}")
                
                # Arrêt si exploration complète
                if coverage >= 0.95:
                    print("🎯 Exploration complète atteinte!")
                    break
                
                time.sleep(0.1)  # Ralentir pour la démonstration
                
        except KeyboardInterrupt:
            print("\n⏹️ Démonstration interrompue par l'utilisateur")
        
        finally:
            # Nettoyage
            if self.viewer:
                self.viewer.stop_realtime_updates()
            
            self._finalize_session([], [])

    def run_single_episode(self, steps: int = 50):
        """
        Exécuter un seul épisode pour tests rapides
        
        Args:
            steps: Nombre de steps
        """
        if not self.is_running:
            self.start_session("single_episode")
        
        print(f"🔬 Exécution d'un épisode: {steps} steps")
        
        start_coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
        total_reward = 0
        
        for step in range(steps):
            step_result = self.coordinator.run_coordinated_step()
            total_reward += sum(step_result['rewards'].values())
            
            if step % 5 == 0:
                coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
                print(f"  Step {step}: Reward={step_result['rewards']}, Couverture={coverage:.1%}")
        
        end_coverage = self.matrix_manager.get_exploration_stats()['coverage_rate']
        
        print(f"📊 Épisode terminé:")
        print(f"  Reward total: {total_reward:.1f}")
        print(f"  Couverture: {start_coverage:.1%} → {end_coverage:.1%}")
        print(f"  Gain: {end_coverage - start_coverage:.1%}")
        
        self._finalize_session([total_reward], [end_coverage])

    def _update_visualization(self):
        """Mettre à jour la visualisation"""
        if self.viewer and hasattr(self, 'last_visualization_update'):
            current_time = time.time()
            if current_time - self.last_visualization_update > 2.0:  # Toutes les 2 secondes
                try:
                    # Créer une visualisation mise à jour
                    agent_positions = [agent.position for agent in self.coordinator.agents]
                    frontier_cells = list(self.matrix_manager.find_frontier_cells())
                    
                    fig = self.viewer.create_static_3d_plot(
                        agent_positions=agent_positions,
                        frontier_cells=frontier_cells,
                        title=f"Exploration - Épisode {self.current_episode}, Step {self.current_step}"
                    )
                    
                    # Sauvegarder périodiquement
                    if self.current_step % 50 == 0:
                        filename = f"visualization_ep{self.current_episode}_step{self.current_step}.html"
                        self.viewer.save_visualization(filename)
                    
                    self.last_visualization_update = current_time
                    
                except Exception as e:
                    self.logger.warning(f"Erreur mise à jour visualisation: {e}")
        else:
            self.last_visualization_update = time.time()

    def _save_step_metrics(self, step: int, step_result: Dict[str, Any]):
        """Sauvegarder les métriques d'un step"""
        if not self.mongo_connector or not self.mongo_connector.is_connected:
            return
        
        try:
            metrics_data = {
                'step': step,
                'global_coverage': self.matrix_manager.get_exploration_stats()['coverage_rate'],
                'explored_cells': self.matrix_manager.get_exploration_stats()['explored'],
                'unknown_cells': self.matrix_manager.get_exploration_stats()['unknown'],
                'obstacle_cells': self.matrix_manager.get_exploration_stats()['obstacles'],
                'coordination_metrics': step_result.get('coordination_metrics', {}),
                'agent_metrics': [
                    {
                        'agent_id': agent.agent_id,
                        'reward': step_result['rewards'].get(agent.agent_id, 0),
                        'position': agent.position,
                        'cells_discovered': agent.cells_discovered
                    }
                    for agent in self.coordinator.agents
                ],
                'computation_time': 0.1  # Simulé
            }
            
            self.mongo_connector.save_metrics_batch([metrics_data], self.session_id)
            
        except Exception as e:
            self.logger.warning(f"Erreur sauvegarde métriques step: {e}")

    def _save_episode_metrics(self, episode: int, reward: float, coverage: float):
        """Sauvegarder les métriques d'un épisode"""
        if not self.mongo_connector or not self.mongo_connector.is_connected:
            return
        
        try:
            # Sauvegarder les performances des agents
            for agent in self.coordinator.agents:
                agent_data = {
                    'agent_id': agent.agent_id,
                    'total_reward': agent.total_reward,
                    'cells_discovered': agent.cells_discovered,
                    'steps_taken': agent.steps_taken,
                    'efficiency': agent.cells_discovered / max(agent.steps_taken, 1),
                    'exploration_rate': agent.exploration_rate,
                    'q_table_size': len(agent.q_table)
                }
                self.mongo_connector.save_agent_performance(agent_data, self.session_id)
            
            # Sauvegarder les données de coordination
            if hasattr(self.coordinator, 'coordination_history') and self.coordinator.coordination_history:
                coord_data = self.coordinator.coordination_history[-1]
                coord_data['step'] = episode
                self.mongo_connector.save_coordination_data(coord_data, self.session_id)
                
        except Exception as e:
            self.logger.warning(f"Erreur sauvegarde métriques épisode: {e}")

    def _finalize_session(self, episode_rewards: List[float], episode_coverages: List[float]):
        """Finaliser la session en cours"""
        if not self.is_running:
            return
        
        duration = time.time() - self.start_time
        final_coverage = episode_coverages[-1] if episode_coverages else 0
        
        print(f"🏁 Session terminée: {self.session_id}")
        print(f"⏱️  Durée: {duration:.1f}s")
        print(f"🎯 Couverture finale: {final_coverage:.1%}")
        print(f"📈 Reward moyen: {np.mean(episode_rewards) if episode_rewards else 0:.1f}")
        
        # Mettre à jour la session dans MongoDB
        if self.mongo_connector and self.mongo_connector.is_connected:
            try:
                update_data = {
                    'final_state': self.matrix_manager.get_exploration_stats(),
                    'performance_metrics': {
                        'episode_rewards': episode_rewards,
                        'episode_coverages': episode_coverages,
                        'average_reward': np.mean(episode_rewards) if episode_rewards else 0,
                        'max_coverage': max(episode_coverages) if episode_coverages else 0
                    },
                    'duration_seconds': duration,
                    'total_steps': self.current_step,
                    'final_coverage': final_coverage,
                    'status': 'completed'
                }
                
                self.mongo_connector.save_exploration_session(update_data, self.session_id)
                
            except Exception as e:
                self.logger.error(f"Erreur finalisation session: {e}")
        
        self.is_running = False
        self.logger.info(f"Session {self.session_id} terminée")

    def export_session(self, session_id: str = None, filename: str = None):
        """
        Exporter une session vers JSON
        
        Args:
            session_id: ID de la session à exporter
            filename: Nom du fichier de sortie
        """
        target_session = session_id or self.session_id
        
        if not target_session:
            print("❌ Aucune session spécifiée")
            return
        
        if self.mongo_connector and self.mongo_connector.is_connected:
            try:
                exported_file = self.mongo_connector.export_session_to_json(target_session, filename)
                print(f"💾 Session exportée: {exported_file}")
            except Exception as e:
                print(f"❌ Erreur export session: {e}")
        else:
            print("❌ MongoDB non disponible pour l'export")

    def cleanup(self):
        """Nettoyer les ressources"""
        print("🧹 Nettoyage des ressources...")
        
        if self.viewer:
            self.viewer.stop_realtime_updates()
        
        if self.mongo_connector:
            self.mongo_connector.close_connection()
        
        print("✅ Ressources nettoyées")

    def __enter__(self):
        """Support du context manager"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Nettoyage automatique avec context manager"""
        self.cleanup()

    def __del__(self):
        """Destructeur"""
        self.cleanup()


def main():
    """Fonction principale avec interface en ligne de commande"""
    parser = argparse.ArgumentParser(
        description="Système d'exploration 3D multi-agents avec Reinforcement Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples d'utilisation:
  # Entraînement complet avec configuration par défaut
  python main.py --mode train
  
  # Démonstration interactive
  python main.py --mode demo --steps 200
  
  # Test rapide d'un épisode
  python main.py --mode single --steps 50
  
  # Entraînement avec configuration personnalisée
  python main.py --mode train --config my_config.json --episodes 500
  
  # Comparaison de stratégies
  python main.py --mode compare --strategies voronoi auction centralized
        """
    )
    
    # Arguments principaux
    parser.add_argument('--mode', 
                       choices=['train', 'demo', 'single', 'compare', 'export'],
                       default='demo',
                       help='Mode d\'exécution (défaut: demo)')
    
    parser.add_argument('--config', 
                       type=str,
                       help='Fichier de configuration JSON')
    
    # Arguments pour l'entraînement
    parser.add_argument('--episodes', 
                       type=int,
                       help='Nombre d\'épisodes d\'entraînement')
    
    parser.add_argument('--steps', 
                       type=int,
                       help='Nombre de steps par épisode')
    
    # Arguments pour la démonstration
    parser.add_argument('--demo-steps', 
                       type=int, default=100,
                       help='Nombre de steps en mode demo')
    
    # Arguments pour l'export
    parser.add_argument('--session-id',
                       type=str,
                       help='ID de session à exporter')
    
    parser.add_argument('--export-file',
                       type=str,
                       help='Fichier de destination pour l\'export')
    
    # Arguments pour la comparaison
    parser.add_argument('--strategies',
                       nargs='+',
                       choices=['voronoi', 'auction', 'centralized', 'random'],
                       help='Stratégies à comparer')
    
    # Arguments techniques
    parser.add_argument('--no-dashboard',
                       action='store_true',
                       help='Désactiver le dashboard')
    
    parser.add_argument('--no-mongo',
                       action='store_true',
                       help='Désactiver MongoDB')
    
    parser.add_argument('--verbose', '-v',
                       action='store_true',
                       help='Mode verbeux')
    
    args = parser.parse_args()
    
    # Configuration basée sur les arguments
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Désactiver les composants si demandé
    config_overrides = {}
    if args.no_dashboard:
        config_overrides['visualization'] = {'enabled': False}
    if args.no_mongo:
        config_overrides['database'] = {'enabled': False}
    
    try:
        # Initialiser le système
        with ExplorationSystem(args.config) as system:
            # Appliquer les overrides de configuration
            if config_overrides:
                for key, value in config_overrides.items():
                    if key in system.config:
                        system.config[key].update(value)
            
            # Initialiser les composants
            system.initialize_components()
            
            # Exécuter selon le mode
            if args.mode == 'train':
                results = system.run_training(
                    num_episodes=args.episodes,
                    steps_per_episode=args.steps
                )
                print(f"🏁 Entraînement terminé - Couverture finale: {results['final_coverage']:.1%}")
                
            elif args.mode == 'demo':
                system.run_demo(steps=args.demo_steps)
                
            elif args.mode == 'single':
                system.run_single_episode(steps=args.steps or 50)
                
            elif args.mode == 'compare':
                compare_strategies(system, args.strategies or ['voronoi', 'auction', 'centralized'])
                
            elif args.mode == 'export':
                system.export_session(
                    session_id=args.session_id,
                    filename=args.export_file
                )
            
    except KeyboardInterrupt:
        print("\n⏹️ Programme interrompu par l'utilisateur")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Erreur critique: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

def compare_strategies(system: ExplorationSystem, strategies: List[str]):
    """
    Comparer différentes stratégies de coordination
    
    Args:
        system: Système d'exploration
        strategies: Liste des stratégies à comparer
    """
    print(f"🔬 Comparaison des stratégies: {', '.join(strategies)}")
    
    results = {}
    
    for strategy in strategies:
        print(f"\n🎯 Test de la stratégie: {strategy}")
        
        # Réinitialiser le système
        system.matrix_manager.reset_exploration()
        system.coordinator.coordination_strategy = strategy
        system.coordinator._initialize_system()
        
        # Exécuter un entraînement court
        training_results = system.run_training(num_episodes=5, steps_per_episode=30)
        
        results[strategy] = {
            'final_coverage': training_results['final_coverage'],
            'average_reward': np.mean(training_results['episode_rewards']),
            'max_coverage': max(training_results['episode_coverages'])
        }
        
        print(f"  ✅ Couverture finale: {results[strategy]['final_coverage']:.1%}")
        print(f"  ✅ Reward moyen: {results[strategy]['average_reward']:.1f}")
    
    # Afficher les résultats comparatifs
    print(f"\n🏆 RÉSULTATS DE LA COMPARAISON")
    print("=" * 50)
    
    for strategy, result in sorted(results.items(), key=lambda x: x[1]['final_coverage'], reverse=True):
        print(f"{strategy.upper():<12} | Couverture: {result['final_coverage']:>6.1%} | "
              f"Reward: {result['average_reward']:>6.1f}")

def create_sample_config():
    """Créer un fichier de configuration exemple"""
    sample_config = {
        "environment": {
            "width": 10,
            "height": 10,
            "depth": 3,
            "obstacle_density": 0.15,
            "vision_range": 2,
            "connectivity": "6"
        },
        "agents": [
            {
                "agent_id": 0,
                "learning_rate": 0.1,
                "discount_factor": 0.9,
                "exploration_rate": 0.3,
                "exploration_decay": 0.995,
                "min_exploration_rate": 0.01,
                "exploration_strategy": "epsilon_greedy",
                "algorithm": "q_learning",
                "memory_size": 1000,
                "batch_size": 32,
                "ucb_c": 2.0,
                "temperature": 1.0
            },
            {
                "agent_id": 1,
                "learning_rate": 0.1,
                "discount_factor": 0.9,
                "exploration_rate": 0.3,
                "exploration_decay": 0.995,
                "min_exploration_rate": 0.01,
                "exploration_strategy": "epsilon_greedy",
                "algorithm": "q_learning",
                "memory_size": 1000,
                "batch_size": 32,
                "ucb_c": 2.0,
                "temperature": 1.0
            }
        ],
        "multi_agent": {
            "num_agents": 2,
            "coordination_strategy": "voronoi",
            "coordination_interval": 5,
            "communication_enabled": True,
            "collision_avoidance": True,
            "zone_assignment": True,
            "voronoi_update_freq": 10,
            "auction_timeout": 5.0
        },
        "training": {
            "num_episodes": 100,
            "steps_per_episode": 50,
            "max_steps": 1000,
            "target_coverage": 0.95,
            "early_stopping": True,
            "save_interval": 10,
            "evaluation_interval": 5
        },
        "reward": {
            "new_cell_reward": 10.0,
            "explored_cell_reward": 0.5,
            "frontier_reward": 5.0,
            "vertical_move_reward": 3.0,
            "stay_penalty": -2.0,
            "movement_cost": -0.2,
            "collision_penalty": -10.0,
            "redundancy_penalty": -1.0,
            "completion_bonus": 100.0,
            "efficiency_bonus": 50.0
        },
        "database": {
            "enabled": True,
            "connection_string": "mongodb://localhost:27017/",
            "database_name": "exploration_3d",
            "save_metrics": True,
            "save_agents": True,
            "save_coordination": True,
            "save_interval": 5,
            "buffer_size": 100
        },
        "visualization": {
            "enabled": True,
            "real_time": True,
            "update_interval": 10,
            "save_plots": True,
            "plot_format": "html",
            "dashboard_port": 8050,
            "colors": {
                "unknown": "lightgray",
                "explored": "lightgreen",
                "obstacle": "red",
                "agent": "blue",
                "frontier": "orange",
                "target": "purple"
            }
        }
    }
    
    filename = "config_sample.json"
    with open(filename, 'w') as f:
        json.dump(sample_config, f, indent=2)
    
    print(f"📁 Configuration exemple créée: {filename}")
    return filename

if __name__ == "__main__":
    # Vérifier si l'utilisateur veut créer un exemple de configuration
    if len(sys.argv) == 2 and sys.argv[1] == '--create-config':
        create_sample_config()
        sys.exit(0)
    
    # Lancer le programme principal
    main()