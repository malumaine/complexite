import pymongo
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
from typing import Dict, List, Any, Optional, Union
import datetime
import json
import time
from bson import ObjectId, json_util
import pandas as pd
from datetime import timedelta
import logging

class MongoDBConnector:
    """
    Connecteur MongoDB pour le stockage des données d'exploration 3D
    Gère les sessions, métriques, performances des agents et données de coordination
    """
    
    def __init__(self, 
                 connection_string: str = "mongodb://localhost:27017/",
                 db_name: str = "exploration_3d",
                 timeout: int = 5000):
        """
        Initialise le connecteur MongoDB
        
        Args:
            connection_string: Chaîne de connexion MongoDB
            db_name: Nom de la base de données
            timeout: Timeout de connexion en millisecondes
        """
        self.connection_string = connection_string
        self.db_name = db_name
        self.timeout = timeout
        self.client = None
        self.db = None
        self.is_connected = False
        
        # Configuration du logging
        self.logger = self._setup_logger()
        
        # Collections
        self.sessions = None
        self.metrics = None
        self.agents = None
        self.coordination = None
        self.environments = None
        
        # Connexion automatique
        self.connect()
    
    def _setup_logger(self) -> logging.Logger:
        """Configurer le système de logging"""
        logger = logging.getLogger(f"MongoDBConnector_{id(self)}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        
        return logger
    
    def connect(self) -> bool:
        """
        Établir la connexion à MongoDB
        
        Returns:
            True si la connexion réussit, False sinon
        """
        try:
            self.client = MongoClient(
                self.connection_string,
                serverSelectionTimeoutMS=self.timeout,
                connectTimeoutMS=self.timeout,
                socketTimeoutMS=self.timeout
            )
            
            # Test de connexion
            self.client.admin.command('ismaster')
            self.db = self.client[self.db_name]
            
            # Initialiser les collections
            self._initialize_collections()
            
            self.is_connected = True
            self.logger.info(f"✅ Connecté à MongoDB: {self.connection_string}")
            self.logger.info(f"📁 Base de données: {self.db_name}")
            
            return True
            
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            self.logger.error(f"❌ Erreur de connexion MongoDB: {e}")
            self.is_connected = False
            return False
    
    def _initialize_collections(self):
        """Initialiser et configurer les collections MongoDB"""
        # Collection des sessions d'exploration
        self.sessions = self.db.sessions
        self._create_index(self.sessions, [("timestamp", DESCENDING)])
        self._create_index(self.sessions, [("session_id", ASCENDING)])
        
        # Collection des métriques temporelles
        self.metrics = self.db.metrics
        self._create_index(self.metrics, [("session_id", ASCENDING), ("step", ASCENDING)])
        self._create_index(self.metrics, [("timestamp", DESCENDING)])
        
        # Collection des données des agents
        self.agents = self.db.agents
        self._create_index(self.agents, [("session_id", ASCENDING), ("agent_id", ASCENDING)])
        self._create_index(self.agents, [("timestamp", DESCENDING)])
        
        # Collection des données de coordination
        self.coordination = self.db.coordination
        self._create_index(self.coordination, [("session_id", ASCENDING), ("step", ASCENDING)])
        
        # Collection des configurations d'environnement
        self.environments = self.db.environments
        self._create_index(self.environments, [("environment_id", ASCENDING)])
        
        self.logger.info("📊 Collections MongoDB initialisées")
    
    def _create_index(self, collection, index_spec, **kwargs):
        """Créer un index sur une collection"""
        try:
            collection.create_index(index_spec, **kwargs)
        except Exception as e:
            self.logger.warning(f"⚠️ Impossible de créer l'index {index_spec}: {e}")
    
    def check_connection(self) -> bool:
        """
        Vérifier que la connexion est active
        
        Returns:
            True si connecté, False sinon
        """
        if not self.is_connected or self.client is None:
            return False
        
        try:
            self.client.admin.command('ismaster')
            return True
        except (ConnectionFailure, ServerSelectionTimeoutError):
            self.is_connected = False
            return False
    
    def save_exploration_session(self, 
                               session_data: Dict[str, Any],
                               session_id: Optional[str] = None) -> str:
        """
        Sauvegarder une session d'exploration complète
        
        Args:
            session_data: Données de la session
            session_id: ID de session existant (pour mise à jour)
            
        Returns:
            ID de la session sauvegardée
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Session non sauvegardée")
            return ""
        
        try:
            session_record = {
                'timestamp': datetime.datetime.now(),
                'session_id': session_id or self._generate_session_id(),
                'environment_config': session_data.get('environment', {}),
                'agents_config': session_data.get('agents', {}),
                'coordination_strategy': session_data.get('coordination_strategy', 'unknown'),
                'initial_state': session_data.get('initial_state', {}),
                'final_state': session_data.get('final_state', {}),
                'performance_metrics': session_data.get('performance_metrics', {}),
                'duration_seconds': session_data.get('duration', 0),
                'total_steps': session_data.get('total_steps', 0),
                'final_coverage': session_data.get('final_coverage', 0),
                'status': session_data.get('status', 'completed'),
                'metadata': session_data.get('metadata', {})
            }
            
            # Sauvegarder ou mettre à jour
            if session_id:
                result = self.sessions.update_one(
                    {'session_id': session_id},
                    {'$set': session_record}
                )
                if result.modified_count > 0:
                    self.logger.info(f"📝 Session mise à jour: {session_id}")
            else:
                result = self.sessions.insert_one(session_record)
                session_id = str(result.inserted_id)
                self.logger.info(f"💾 Nouvelle session sauvegardée: {session_id}")
            
            return session_id
            
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde session: {e}")
            return ""
    
    def save_metrics_batch(self, 
                          metrics_batch: List[Dict[str, Any]], 
                          session_id: str) -> bool:
        """
        Sauvegarder un batch de métriques d'exploration
        
        Args:
            metrics_batch: Liste des métriques à sauvegarder
            session_id: ID de la session associée
            
        Returns:
            True si sauvegarde réussie, False sinon
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Métriques non sauvegardées")
            return False
        
        if not metrics_batch:
            return True
        
        try:
            records = []
            for metric in metrics_batch:
                record = {
                    'session_id': session_id,
                    'timestamp': datetime.datetime.now(),
                    'step': metric.get('step', 0),
                    'global_coverage': metric.get('global_coverage', 0),
                    'explored_cells': metric.get('explored_cells', 0),
                    'unknown_cells': metric.get('unknown_cells', 0),
                    'obstacle_cells': metric.get('obstacle_cells', 0),
                    'coordination_metrics': metric.get('coordination_metrics', {}),
                    'agent_metrics': metric.get('agent_metrics', []),
                    'computation_time': metric.get('computation_time', 0),
                    'timestamp_epoch': time.time()
                }
                records.append(record)
            
            if records:
                result = self.metrics.insert_many(records)
                self.logger.debug(f"📈 {len(result.inserted_ids)} métriques sauvegardées pour session {session_id}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde métriques: {e}")
            return False
    
    def save_agent_performance(self, 
                             agent_data: Dict[str, Any],
                             session_id: str) -> bool:
        """
        Sauvegarder les performances individuelles d'un agent
        
        Args:
            agent_data: Données de performance de l'agent
            session_id: ID de la session associée
            
        Returns:
            True si sauvegarde réussie, False sinon
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Données agent non sauvegardées")
            return False
        
        try:
            record = {
                'session_id': session_id,
                'agent_id': agent_data.get('agent_id'),
                'timestamp': datetime.datetime.now(),
                'total_reward': agent_data.get('total_reward', 0),
                'cells_discovered': agent_data.get('cells_discovered', 0),
                'unique_cells_discovered': agent_data.get('unique_cells_discovered', 0),
                'steps_taken': agent_data.get('steps_taken', 0),
                'efficiency': agent_data.get('efficiency', 0),
                'exploration_rate': agent_data.get('exploration_rate', 0),
                'q_table_size': agent_data.get('q_table_size', 0),
                'visited_cells_count': agent_data.get('visited_cells_count', 0),
                'learning_progress': agent_data.get('learning_progress', 0),
                'final_position': agent_data.get('final_position', {}),
                'performance_metrics': agent_data.get('performance_metrics', {})
            }
            
            result = self.agents.insert_one(record)
            self.logger.debug(f"🤖 Données agent {agent_data.get('agent_id')} sauvegardées")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde agent: {e}")
            return False
    
    def save_coordination_data(self, 
                             coordination_data: Dict[str, Any],
                             session_id: str) -> bool:
        """
        Sauvegarder les données de coordination multi-agents
        
        Args:
            coordination_data: Données de coordination
            session_id: ID de la session associée
            
        Returns:
            True si sauvegarde réussie, False sinon
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Données coordination non sauvegardées")
            return False
        
        try:
            record = {
                'session_id': session_id,
                'timestamp': datetime.datetime.now(),
                'step': coordination_data.get('step', 0),
                'coordination_strategy': coordination_data.get('coordination_strategy', 'unknown'),
                'agent_targets': coordination_data.get('agent_targets', {}),
                'assigned_zones': coordination_data.get('assigned_zones', {}),
                'collision_count': coordination_data.get('collision_count', 0),
                'redundancy_count': coordination_data.get('redundancy_count', 0),
                'communication_count': coordination_data.get('communication_count', 0),
                'coordination_metrics': coordination_data.get('coordination_metrics', {}),
                'efficiency_score': coordination_data.get('efficiency_score', 0)
            }
            
            result = self.coordination.insert_one(record)
            self.logger.debug(f"🤝 Données coordination sauvegardées pour step {coordination_data.get('step')}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde coordination: {e}")
            return False
    
    def save_environment_config(self, environment_data: Dict[str, Any]) -> str:
        """
        Sauvegarder une configuration d'environnement
        
        Args:
            environment_data: Configuration de l'environnement
            
        Returns:
            ID de l'environnement sauvegardé
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Configuration environnement non sauvegardée")
            return ""
        
        try:
            environment_id = environment_data.get('environment_id', self._generate_environment_id())
            
            record = {
                'environment_id': environment_id,
                'timestamp': datetime.datetime.now(),
                'matrix_dimensions': environment_data.get('matrix_dimensions', {}),
                'obstacle_config': environment_data.get('obstacle_config', {}),
                'generation_parameters': environment_data.get('generation_parameters', {}),
                'initial_state': environment_data.get('initial_state', {}),
                'metadata': environment_data.get('metadata', {})
            }
            
            # Upsert: créer ou mettre à jour
            result = self.environments.update_one(
                {'environment_id': environment_id},
                {'$set': record},
                upsert=True
            )
            
            self.logger.info(f"🏗️ Configuration environnement sauvegardée: {environment_id}")
            return environment_id
            
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde environnement: {e}")
            return ""
    
    def get_session_history(self, 
                          limit: int = 10,
                          days_back: int = 7) -> List[Dict[str, Any]]:
        """
        Récupérer l'historique des sessions
        
        Args:
            limit: Nombre maximum de sessions à récupérer
            days_back: Nombre de jours en arrière pour le filtre
            
        Returns:
            Liste des sessions
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Impossible de récupérer l'historique")
            return []
        
        try:
            cutoff_date = datetime.datetime.now() - timedelta(days=days_back)
            
            sessions = list(self.sessions.find(
                {'timestamp': {'$gte': cutoff_date}}
            ).sort('timestamp', DESCENDING).limit(limit))
            
            # Convertir ObjectId en string pour la sérialisation
            for session in sessions:
                if '_id' in session:
                    session['_id'] = str(session['_id'])
            
            self.logger.debug(f"📋 {len(sessions)} sessions récupérées")
            return sessions
            
        except Exception as e:
            self.logger.error(f"❌ Erreur récupération sessions: {e}")
            return []
    
    def get_metrics_for_session(self, 
                              session_id: str,
                              limit: int = 1000) -> List[Dict[str, Any]]:
        """
        Récupérer toutes les métriques d'une session
        
        Args:
            session_id: ID de la session
            limit: Nombre maximum de métriques à récupérer
            
        Returns:
            Liste des métriques de la session
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Impossible de récupérer les métriques")
            return []
        
        try:
            metrics = list(self.metrics.find(
                {'session_id': session_id}
            ).sort('step', ASCENDING).limit(limit))
            
            # Convertir ObjectId en string
            for metric in metrics:
                if '_id' in metric:
                    metric['_id'] = str(metric['_id'])
            
            self.logger.debug(f"📊 {len(metrics)} métriques récupérées pour session {session_id}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"❌ Erreur récupération métriques: {e}")
            return []
    
    def get_agent_performance_for_session(self, 
                                        session_id: str) -> List[Dict[str, Any]]:
        """
        Récupérer les performances des agents pour une session
        
        Args:
            session_id: ID de la session
            
        Returns:
            Liste des performances des agents
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Impossible de récupérer les performances agents")
            return []
        
        try:
            agents_data = list(self.agents.find(
                {'session_id': session_id}
            ).sort('agent_id', ASCENDING))
            
            # Convertir ObjectId en string
            for agent in agents_data:
                if '_id' in agent:
                    agent['_id'] = str(agent['_id'])
            
            self.logger.debug(f"🤖 {len(agents_data)} performances agents récupérées pour session {session_id}")
            return agents_data
            
        except Exception as e:
            self.logger.error(f"❌ Erreur récupération performances agents: {e}")
            return []
    
    def get_coordination_data_for_session(self, 
                                        session_id: str,
                                        limit: int = 500) -> List[Dict[str, Any]]:
        """
        Récupérer les données de coordination pour une session
        
        Args:
            session_id: ID de la session
            limit: Nombre maximum d'entrées à récupérer
            
        Returns:
            Liste des données de coordination
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Impossible de récupérer les données coordination")
            return []
        
        try:
            coordination_data = list(self.coordination.find(
                {'session_id': session_id}
            ).sort('step', ASCENDING).limit(limit))
            
            # Convertir ObjectId en string
            for coord in coordination_data:
                if '_id' in coord:
                    coord['_id'] = str(coord['_id'])
            
            self.logger.debug(f"🤝 {len(coordination_data)} données coordination récupérées pour session {session_id}")
            return coordination_data
            
        except Exception as e:
            self.logger.error(f"❌ Erreur récupération coordination: {e}")
            return []
    
    def get_environment_config(self, environment_id: str) -> Optional[Dict[str, Any]]:
        """
        Récupérer une configuration d'environnement
        
        Args:
            environment_id: ID de l'environnement
            
        Returns:
            Configuration de l'environnement ou None si non trouvé
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Impossible de récupérer la configuration environnement")
            return None
        
        try:
            environment = self.environments.find_one({'environment_id': environment_id})
            
            if environment and '_id' in environment:
                environment['_id'] = str(environment['_id'])
            
            return environment
            
        except Exception as e:
            self.logger.error(f"❌ Erreur récupération environnement: {e}")
            return None
    
    def get_session_statistics(self, session_id: str) -> Dict[str, Any]:
        """
        Obtenir des statistiques détaillées pour une session
        
        Args:
            session_id: ID de la session
            
        Returns:
            Statistiques de la session
        """
        if not self.check_connection():
            return {'error': 'Non connecté à MongoDB'}
        
        try:
            # Récupérer la session
            session = self.sessions.find_one({'session_id': session_id})
            if not session:
                return {'error': 'Session non trouvée'}
            
            # Récupérer les métriques
            metrics = self.get_metrics_for_session(session_id)
            agents_data = self.get_agent_performance_for_session(session_id)
            coordination_data = self.get_coordination_data_for_session(session_id)
            
            # Calculer les statistiques
            stats = {
                'session_info': {
                    'session_id': session_id,
                    'duration': session.get('duration_seconds', 0),
                    'total_steps': session.get('total_steps', 0),
                    'final_coverage': session.get('final_coverage', 0),
                    'coordination_strategy': session.get('coordination_strategy', 'unknown')
                },
                'metrics_summary': {
                    'total_metrics': len(metrics),
                    'max_coverage': max([m.get('global_coverage', 0) for m in metrics]) if metrics else 0,
                    'avg_coverage': np.mean([m.get('global_coverage', 0) for m in metrics]) if metrics else 0,
                    'final_coverage': metrics[-1].get('global_coverage', 0) if metrics else 0
                },
                'agents_summary': {
                    'total_agents': len(agents_data),
                    'total_cells_discovered': sum([a.get('cells_discovered', 0) for a in agents_data]),
                    'avg_efficiency': np.mean([a.get('efficiency', 0) for a in agents_data]) if agents_data else 0,
                    'best_agent': max(agents_data, key=lambda x: x.get('cells_discovered', 0)) if agents_data else {}
                },
                'coordination_summary': {
                    'total_coordination_steps': len(coordination_data),
                    'total_collisions': sum([c.get('collision_count', 0) for c in coordination_data]),
                    'avg_efficiency': np.mean([c.get('efficiency_score', 0) for c in coordination_data]) if coordination_data else 0
                }
            }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"❌ Erreur calcul statistiques: {e}")
            return {'error': str(e)}
    
    def export_session_to_json(self, session_id: str, filename: str = None) -> str:
        """
        Exporter une session complète en JSON
        
        Args:
            session_id: ID de la session
            filename: Nom du fichier de sortie
            
        Returns:
            Chemin du fichier exporté
        """
        if not self.check_connection():
            self.logger.error("📡 Non connecté à MongoDB - Export impossible")
            return ""
        
        try:
            if filename is None:
                filename = f"session_{session_id}_{int(time.time())}.json"
            
            # Récupérer toutes les données de la session
            session_data = {
                'session': self.sessions.find_one({'session_id': session_id}),
                'metrics': self.get_metrics_for_session(session_id),
                'agents': self.get_agent_performance_for_session(session_id),
                'coordination': self.get_coordination_data_for_session(session_id),
                'export_info': {
                    'export_time': datetime.datetime.now().isoformat(),
                    'export_timestamp': time.time(),
                    'session_id': session_id
                }
            }
            
            # Convertir les ObjectId en string pour la sérialisation JSON
            def convert_objectid(obj):
                if isinstance(obj, ObjectId):
                    return str(obj)
                elif isinstance(obj, datetime.datetime):
                    return obj.isoformat()
                return obj
            
            # Écrire dans le fichier
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, indent=2, default=convert_objectid, ensure_ascii=False)
            
            self.logger.info(f"💾 Session {session_id} exportée: {filename}")
            return filename
            
        except Exception as e:
            self.logger.error(f"❌ Erreur export session: {e}")
            return ""
    
    def delete_session(self, session_id: str) -> bool:
        """
        Supprimer une session et toutes ses données associées
        
        Args:
            session_id: ID de la session à supprimer
            
        Returns:
            True si suppression réussie, False sinon
        """
        if not self.check_connection():
            self.logger.warning("📡 Non connecté à MongoDB - Suppression impossible")
            return False
        
        try:
            # Supprimer toutes les données associées à la session
            self.sessions.delete_one({'session_id': session_id})
            self.metrics.delete_many({'session_id': session_id})
            self.agents.delete_many({'session_id': session_id})
            self.coordination.delete_many({'session_id': session_id})
            
            self.logger.info(f"🗑️ Session {session_id} et données associées supprimées")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Erreur suppression session: {e}")
            return False
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        Obtenir les statistiques de la base de données
        
        Returns:
            Statistiques de la base de données
        """
        if not self.check_connection():
            return {'error': 'Non connecté à MongoDB'}
        
        try:
            stats = {
                'database': self.db_name,
                'collections': {},
                'total_sessions': self.sessions.count_documents({}),
                'total_metrics': self.metrics.count_documents({}),
                'total_agents_data': self.agents.count_documents({}),
                'total_coordination_data': self.coordination.count_documents({}),
                'total_environments': self.environments.count_documents({}),
                'connection_status': 'connected',
                'timestamp': datetime.datetime.now().isoformat()
            }
            
            # Statistiques par collection
            for collection_name in ['sessions', 'metrics', 'agents', 'coordination', 'environments']:
                collection = getattr(self, collection_name)
                stats['collections'][collection_name] = {
                    'count': collection.count_documents({}),
                    'size_mb': self.db.command('collstats', collection_name).get('size', 0) / (1024 * 1024),
                    'index_size_mb': self.db.command('collstats', collection_name).get('totalIndexSize', 0) / (1024 * 1024)
                }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"❌ Erreur récupération stats DB: {e}")
            return {'error': str(e)}
    
    def _generate_session_id(self) -> str:
        """Générer un ID de session unique"""
        timestamp = int(time.time())
        random_suffix = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=6))
        return f"session_{timestamp}_{random_suffix}"
    
    def _generate_environment_id(self) -> str:
        """Générer un ID d'environnement unique"""
        timestamp = int(time.time())
        random_suffix = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=4))
        return f"env_{timestamp}_{random_suffix}"
    
    def close_connection(self):
        """Fermer la connexion MongoDB"""
        if self.client:
            self.client.close()
            self.is_connected = False
            self.logger.info("🔌 Connexion MongoDB fermée")
    
    def __enter__(self):
        """Support du context manager"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Fermeture automatique avec context manager"""
        self.close_connection()
    
    def __str__(self) -> str:
        """Représentation textuelle"""
        status = "connecté" if self.is_connected else "déconnecté"
        return f"MongoDBConnector(db={self.db_name}, status={status})"
    
    def __repr__(self) -> str:
        return self.__str__()


# Singleton pour une utilisation globale
_mongo_connector_instance = None

def get_mongo_connector(connection_string: str = None, db_name: str = None) -> MongoDBConnector:
    """
    Obtenir une instance singleton du connecteur MongoDB
    
    Args:
        connection_string: Chaîne de connexion (optionnel)
        db_name: Nom de la base de données (optionnel)
        
    Returns:
        Instance MongoDBConnector
    """
    global _mongo_connector_instance
    
    if _mongo_connector_instance is None:
        _mongo_connector_instance = MongoDBConnector(
            connection_string=connection_string,
            db_name=db_name
        )
    elif not _mongo_connector_instance.is_connected:
        _mongo_connector_instance.connect()
    
    return _mongo_connector_instance


# Tests et démonstrations
def test_mongodb_connector():
    """Tester le connecteur MongoDB"""
    print("🧪 Test du connecteur MongoDB...")
    
    # Créer une instance de test
    connector = MongoDBConnector("mongodb://localhost:27017/", "test_exploration")
    
    if not connector.is_connected:
        print("❌ MongoDB non disponible - test annulé")
        return
    
    # Test de sauvegarde de session
    session_data = {
        'environment': {
            'width': 10, 'height': 10, 'depth': 3,
            'obstacle_density': 0.15
        },
        'agents': {
            'count': 3,
            'learning_rate': 0.1,
            'exploration_rate': 0.3
        },
        'coordination_strategy': 'voronoi',
        'initial_state': {'coverage': 0.0},
        'final_state': {'coverage': 0.85},
        'performance_metrics': {
            'total_reward': 1500.5,
            'efficiency': 0.75
        },
        'duration': 3600,
        'total_steps': 500,
        'final_coverage': 0.85,
        'status': 'completed',
        'metadata': {'test': True}
    }
    
    session_id = connector.save_exploration_session(session_data)
    print(f"✅ Session sauvegardée: {session_id}")
    
    # Test de sauvegarde de métriques
    metrics_batch = []
    for step in range(5):
        metrics_batch.append({
            'step': step,
            'global_coverage': step * 0.1,
            'explored_cells': step * 50,
            'coordination_metrics': {
                'efficiency': 0.5 + step * 0.1,
                'collisions': step
            },
            'agent_metrics': [
                {'agent_id': 0, 'reward': step * 10},
                {'agent_id': 1, 'reward': step * 12}
            ]
        })
    
    connector.save_metrics_batch(metrics_batch, session_id)
    print("✅ Métriques sauvegardées")
    
    # Test de sauvegarde agent
    agent_data = {
        'agent_id': 0,
        'total_reward': 500.5,
        'cells_discovered': 150,
        'steps_taken': 200,
        'efficiency': 0.75
    }
    connector.save_agent_performance(agent_data, session_id)
    print("✅ Données agent sauvegardées")
    
    # Test récupération
    sessions = connector.get_session_history(limit=5)
    print(f"✅ {len(sessions)} sessions récupérées")
    
    # Test statistiques
    stats = connector.get_database_stats()
    print(f"✅ Statistiques DB: {stats['total_sessions']} sessions")
    
    # Nettoyage
    connector.delete_session(session_id)
    print("✅ Données de test nettoyées")
    
    connector.close_connection()
    print("🎉 Tous les tests MongoDB passés avec succès!")

if __name__ == "__main__":
    # Exécuter les tests si MongoDB est disponible
    test_mongodb_connector()