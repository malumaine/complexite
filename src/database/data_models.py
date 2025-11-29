from typing import List, Dict, Any, Optional, Union, Tuple
from pydantic import BaseModel, Field, validator
from datetime import datetime
from enum import Enum
import numpy as np
from typing import Literal

class ExplorationStatus(str, Enum):
    """Statuts possibles d'une session d'exploration"""
    RUNNING = "running"
    COMPLETED = "completed"
    PAUSED = "paused"
    FAILED = "failed"
    CANCELLED = "cancelled"

class CoordinationStrategy(str, Enum):
    """Stratégies de coordination disponibles"""
    VORONOI = "voronoi"
    AUCTION = "auction"
    CENTRALIZED = "centralized"
    RANDOM = "random"
    GREEDY = "greedy"

class RLAlgorithm(str, Enum):
    """Algorithmes RL disponibles"""
    Q_LEARNING = "q_learning"
    DQN = "dqn"
    PPO = "ppo"
    A2C = "a2c"
    SARSA = "sarsa"

class ExplorationStrategy(str, Enum):
    """Stratégies d'exploration disponibles"""
    EPSILON_GREEDY = "epsilon_greedy"
    UCB = "ucb"
    BOLTZMANN = "boltzmann"
    THOMPSON = "thompson"

class CellStatus(int, Enum):
    """Statuts possibles d'une cellule dans la matrice 3D"""
    UNKNOWN = 0
    FREE = 1
    OBSTACLE = 2

class Matrix3DConfig(BaseModel):
    """
    Configuration de la matrice 3D
    """
    width: int = Field(..., gt=0, description="Largeur de la grille (axe X)")
    height: int = Field(..., gt=0, description="Hauteur de la grille (axe Y)")
    depth: int = Field(..., gt=0, description="Profondeur/étages de la grille (axe Z)")
    obstacle_density: float = Field(0.2, ge=0.0, le=1.0, description="Densité des obstacles (0.0 à 1.0)")
    vision_range: int = Field(1, ge=1, le=10, description="Portée de vision des agents")
    connectivity: str = Field("6", description="Connectivité: '6' ou '26'")
    
    @validator('width', 'height', 'depth')
    def validate_dimensions(cls, v):
        if v > 100:
            raise ValueError("Les dimensions ne peuvent pas dépasser 100")
        return v
    
    @property
    def total_cells(self) -> int:
        """Nombre total de cellules dans la matrice"""
        return self.width * self.height * self.depth

class RLAgentConfig(BaseModel):
    """
    Configuration d'un agent Reinforcement Learning
    """
    agent_id: int = Field(..., ge=0, description="ID unique de l'agent")
    learning_rate: float = Field(0.1, ge=0.0, le=1.0, description="Taux d'apprentissage (alpha)")
    discount_factor: float = Field(0.9, ge=0.0, le=1.0, description="Facteur d'actualisation (gamma)")
    exploration_rate: float = Field(0.3, ge=0.0, le=1.0, description="Taux d'exploration initial (epsilon)")
    exploration_decay: float = Field(0.995, ge=0.0, le=1.0, description="Décroissance du taux d'exploration")
    min_exploration_rate: float = Field(0.01, ge=0.0, le=1.0, description="Taux d'exploration minimum")
    exploration_strategy: ExplorationStrategy = Field(ExplorationStrategy.EPSILON_GREEDY, description="Stratégie d'exploration")
    algorithm: RLAlgorithm = Field(RLAlgorithm.Q_LEARNING, description="Algorithme RL utilisé")
    memory_size: int = Field(1000, ge=100, description="Taille de la mémoire de replay")
    batch_size: int = Field(32, ge=1, description="Taille des batches d'apprentissage")
    
    # Paramètres spécifiques aux stratégies
    ucb_c: float = Field(2.0, ge=0.0, description="Paramètre de confiance pour UCB")
    temperature: float = Field(1.0, ge=0.1, description="Température pour Boltzmann")
    
    @validator('learning_rate', 'discount_factor', 'exploration_rate')
    def validate_probabilities(cls, v):
        if v < 0 or v > 1:
            raise ValueError("Doit être entre 0 et 1")
        return v

class MultiAgentConfig(BaseModel):
    """
    Configuration du système multi-agents
    """
    num_agents: int = Field(..., ge=1, le=10, description="Nombre d'agents")
    coordination_strategy: CoordinationStrategy = Field(CoordinationStrategy.VORONOI, description="Stratégie de coordination")
    coordination_interval: int = Field(5, ge=1, description="Intervalle de coordination (en steps)")
    communication_enabled: bool = Field(True, description="Activation de la communication")
    collision_avoidance: bool = Field(True, description="Activation de l'évitement de collisions")
    zone_assignment: bool = Field(True, description="Activation de l'attribution de zones")
    
    # Paramètres spécifiques aux stratégies
    voronoi_update_freq: int = Field(10, ge=1, description="Fréquence de mise à jour Voronoi")
    auction_timeout: float = Field(5.0, ge=0.0, description="Timeout pour les enchères")
    
    @validator('num_agents')
    def validate_agent_count(cls, v):
        if v < 1:
            raise ValueError("Doit avoir au moins 1 agent")
        return v

class TrainingConfig(BaseModel):
    """
    Configuration de l'entraînement
    """
    num_episodes: int = Field(100, ge=1, description="Nombre d'épisodes d'entraînement")
    steps_per_episode: int = Field(50, ge=1, description="Nombre de steps par épisode")
    max_steps: int = Field(1000, ge=1, description="Nombre maximum de steps total")
    target_coverage: float = Field(0.95, ge=0.0, le=1.0, description="Couverture cible pour arrêt")
    early_stopping: bool = Field(True, description="Arrêt anticipé si objectif atteint")
    save_interval: int = Field(10, ge=1, description="Intervalle de sauvegarde des modèles")
    evaluation_interval: int = Field(5, ge=1, description="Intervalle d'évaluation")
    
    @validator('target_coverage')
    def validate_coverage(cls, v):
        if v <= 0 or v > 1:
            raise ValueError("La couverture doit être entre 0 et 1")
        return v

class RewardConfig(BaseModel):
    """
    Configuration du système de récompenses
    """
    # Récompenses pour l'exploration
    new_cell_reward: float = Field(10.0, description="Récompense pour nouvelle cellule découverte")
    explored_cell_reward: float = Field(0.5, description="Récompense pour cellule déjà explorée")
    frontier_reward: float = Field(5.0, description="Récompense pour exploration de frontière")
    vertical_move_reward: float = Field(3.0, description="Récompense pour mouvement vertical")
    
    # Pénalités
    stay_penalty: float = Field(-2.0, description="Pénalité pour rester sur place")
    movement_cost: float = Field(-0.2, description="Coût de mouvement de base")
    collision_penalty: float = Field(-10.0, description="Pénalité pour collision")
    redundancy_penalty: float = Field(-1.0, description="Pénalité pour redondance")
    
    # Récompenses terminales
    completion_bonus: float = Field(100.0, description="Bonus pour exploration complète")
    efficiency_bonus: float = Field(50.0, description="Bonus pour haute efficacité")
    
    @validator('new_cell_reward', 'completion_bonus')
    def validate_positive_rewards(cls, v):
        if v < 0:
            raise ValueError("Les récompenses doivent être positives")
        return v

class DatabaseConfig(BaseModel):
    """
    Configuration de la base de données
    """
    enabled: bool = Field(True, description="Activation de la sauvegarde en base")
    connection_string: str = Field("mongodb://localhost:27017/", description="Chaîne de connexion MongoDB")
    database_name: str = Field("exploration_3d", description="Nom de la base de données")
    save_metrics: bool = Field(True, description="Sauvegarde des métriques")
    save_agents: bool = Field(True, description="Sauvegarde des données agents")
    save_coordination: bool = Field(True, description="Sauvegarde des données de coordination")
    save_interval: int = Field(5, ge=1, description="Intervalle de sauvegarde")
    buffer_size: int = Field(100, ge=10, description="Taille du buffer avant sauvegarde")

class VisualizationConfig(BaseModel):
    """
    Configuration de la visualisation
    """
    enabled: bool = Field(True, description="Activation de la visualisation")
    real_time: bool = Field(True, description="Visualisation en temps réel")
    update_interval: int = Field(10, ge=1, description="Intervalle de mise à jour (ms)")
    save_plots: bool = Field(True, description="Sauvegarde des graphiques")
    plot_format: str = Field("html", description="Format des graphiques (html, png, jpg)")
    dashboard_port: int = Field(8050, ge=1000, le=9999, description="Port du dashboard")
    
    # Couleurs pour la visualisation
    colors: Dict[str, str] = Field(
        default={
            "unknown": "lightgray",
            "explored": "lightgreen", 
            "obstacle": "red",
            "agent": "blue",
            "frontier": "orange",
            "target": "purple"
        },
        description="Couleurs pour la visualisation"
    )

class EnvironmentState(BaseModel):
    """
    État courant de l'environnement
    """
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage de l'état")
    coverage_rate: float = Field(0.0, ge=0.0, le=1.0, description="Taux de couverture actuel")
    explored_cells: int = Field(0, ge=0, description="Nombre de cellules explorées")
    unknown_cells: int = Field(0, ge=0, description="Nombre de cellules inconnues")
    obstacle_cells: int = Field(0, ge=0, description="Nombre d'obstacles")
    frontier_cells: int = Field(0, ge=0, description="Nombre de cellules frontières")
    
    # Statistiques par étage
    floor_stats: Dict[int, Dict[str, int]] = Field(
        default_factory=dict,
        description="Statistiques détaillées par étage"
    )
    
    @property
    def total_cells(self) -> int:
        """Nombre total de cellules"""
        return self.explored_cells + self.unknown_cells + self.obstacle_cells
    
    @validator('coverage_rate')
    def validate_coverage(cls, v, values):
        if 'explored_cells' in values and 'unknown_cells' in values:
            total_explorable = values['explored_cells'] + values['unknown_cells']
            if total_explorable > 0:
                calculated = values['explored_cells'] / total_explorable
                if abs(v - calculated) > 0.01:
                    raise ValueError("Incohérence dans le taux de couverture")
        return v

class AgentState(BaseModel):
    """
    État courant d'un agent
    """
    agent_id: int = Field(..., ge=0, description="ID de l'agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")
    position: Tuple[int, int, int] = Field(..., description="Position 3D (x, y, z)")
    position_index: int = Field(..., ge=0, description="Index de position dans la matrice")
    cells_discovered: int = Field(0, ge=0, description="Cellules découvertes par cet agent")
    total_reward: float = Field(0.0, description="Récompense totale accumulée")
    steps_taken: int = Field(0, ge=0, description="Nombre de steps effectués")
    exploration_rate: float = Field(0.0, ge=0.0, le=1.0, description="Taux d'exploration actuel")
    efficiency: float = Field(0.0, ge=0.0, description="Efficacité (cellules/step)")
    
    # État interne de l'agent
    visited_cells: List[int] = Field(default_factory=list, description="Cellules visitées")
    current_target: Optional[Tuple[int, int, int]] = Field(None, description="Cible actuelle")
    q_table_size: int = Field(0, ge=0, description="Taille de la Q-table")
    
    @validator('position')
    def validate_position(cls, v):
        if len(v) != 3:
            raise ValueError("La position doit avoir 3 coordonnées (x, y, z)")
        if any(coord < 0 for coord in v):
            raise ValueError("Les coordonnées ne peuvent pas être négatives")
        return v

class CoordinationState(BaseModel):
    """
    État de la coordination multi-agents
    """
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")
    step: int = Field(0, ge=0, description="Step courant")
    strategy: CoordinationStrategy = Field(..., description="Stratégie de coordination utilisée")
    
    # Assignations des cibles
    agent_targets: Dict[int, Tuple[int, int, int]] = Field(
        default_factory=dict,
        description="Cibles assignées à chaque agent"
    )
    
    # Zones assignées
    assigned_zones: Dict[int, List[Tuple[int, int, int]]] = Field(
        default_factory=dict,
        description="Zones assignées à chaque agent"
    )
    
    # Métriques de coordination
    collision_count: int = Field(0, ge=0, description="Nombre de collisions détectées")
    redundancy_count: int = Field(0, ge=0, description="Nombre de redondances détectées")
    communication_count: int = Field(0, ge=0, description="Nombre de communications")
    efficiency_score: float = Field(0.0, ge=0.0, le=1.0, description="Score d'efficacité de coordination")
    
    # Détails des décisions
    decision_log: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Log des décisions de coordination"
    )

class StepMetrics(BaseModel):
    """
    Métriques pour un step d'exploration
    """
    session_id: str = Field(..., description="ID de la session")
    step: int = Field(..., ge=0, description="Numéro du step")
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")
    
    # Métriques globales
    global_coverage: float = Field(0.0, ge=0.0, le=1.0, description="Couverture globale")
    explored_cells: int = Field(0, ge=0, description="Cellules explorées totales")
    unknown_cells: int = Field(0, ge=0, description="Cellules inconnues totales")
    obstacle_cells: int = Field(0, ge=0, description="Obstacles totaux")
    
    # Métriques de performance
    total_reward: float = Field(0.0, description="Récompense totale à ce step")
    average_reward: float = Field(0.0, description="Récompense moyenne par agent")
    exploration_efficiency: float = Field(0.0, ge=0.0, description="Efficacité d'exploration")
    
    # Métriques de coordination
    coordination_metrics: CoordinationState = Field(..., description="État de coordination")
    
    # Métriques par agent
    agent_metrics: List[AgentState] = Field(
        default_factory=list,
        description="Métriques individuelles des agents"
    )
    
    # Temps de calcul
    computation_time: float = Field(0.0, ge=0.0, description="Temps de calcul pour ce step (ms)")
    
    @validator('global_coverage')
    def validate_global_coverage(cls, v, values):
        if 'explored_cells' in values and 'unknown_cells' in values:
            total_explorable = values['explored_cells'] + values['unknown_cells']
            if total_explorable > 0:
                calculated = values['explored_cells'] / total_explorable
                if abs(v - calculated) > 0.01:
                    raise ValueError("Incohérence dans la couverture globale")
        return v

class ExplorationSession(BaseModel):
    """
    Session complète d'exploration
    """
    session_id: str = Field(..., description="ID unique de la session")
    timestamp: datetime = Field(default_factory=datetime.now, description="Date de création")
    
    # Configuration
    environment_config: Matrix3DConfig = Field(..., description="Configuration de l'environnement")
    agents_config: List[RLAgentConfig] = Field(..., description="Configuration des agents")
    multi_agent_config: MultiAgentConfig = Field(..., description="Configuration multi-agents")
    training_config: TrainingConfig = Field(..., description="Configuration de l'entraînement")
    reward_config: RewardConfig = Field(..., description="Configuration des récompenses")
    
    # États
    initial_state: EnvironmentState = Field(..., description="État initial")
    final_state: EnvironmentState = Field(..., description="État final")
    current_state: Optional[EnvironmentState] = Field(None, description="État courant (si en cours)")
    
    # Performance
    performance_metrics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Métriques de performance globales"
    )
    
    # Durée et progression
    duration_seconds: float = Field(0.0, ge=0.0, description="Durée totale en secondes")
    total_steps: int = Field(0, ge=0, description="Nombre total de steps")
    final_coverage: float = Field(0.0, ge=0.0, le=1.0, description="Couverture finale")
    
    # Statut
    status: ExplorationStatus = Field(ExplorationStatus.RUNNING, description="Statut de la session")
    
    # Métadonnées
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Métadonnées supplémentaires"
    )
    
    @validator('agents_config')
    def validate_agents_count(cls, v, values):
        if 'multi_agent_config' in values:
            expected_count = values['multi_agent_config'].num_agents
            if len(v) != expected_count:
                raise ValueError(f"Nombre d'agents incohérent: {len(v)} vs {expected_count}")
        return v
    
    @property
    def is_completed(self) -> bool:
        """Vérifier si la session est terminée"""
        return self.status == ExplorationStatus.COMPLETED
    
    @property
    def is_running(self) -> bool:
        """Vérifier si la session est en cours"""
        return self.status == ExplorationStatus.RUNNING

class AgentPerformance(BaseModel):
    """
    Performance individuelle d'un agent sur une session
    """
    session_id: str = Field(..., description="ID de la session")
    agent_id: int = Field(..., ge=0, description="ID de l'agent")
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")
    
    # Performance globale
    total_reward: float = Field(0.0, description="Récompense totale")
    cells_discovered: int = Field(0, ge=0, description="Cellules découvertes")
    unique_cells_discovered: int = Field(0, ge=0, description="Cellules uniques découvertes")
    steps_taken: int = Field(0, ge=0, description="Steps effectués")
    efficiency: float = Field(0.0, ge=0.0, description="Efficacité (cellules/step)")
    
    # Apprentissage
    exploration_rate: float = Field(0.0, ge=0.0, le=1.0, description="Taux d'exploration final")
    q_table_size: int = Field(0, ge=0, description="Taille de la Q-table")
    learning_progress: List[float] = Field(
        default_factory=list,
        description="Progrès d'apprentissage au cours du temps"
    )
    
    # Positions et trajectoire
    visited_cells_count: int = Field(0, ge=0, description="Nombre de cellules visitées")
    final_position: Tuple[int, int, int] = Field(..., description="Position finale")
    trajectory: List[Tuple[int, int, int]] = Field(
        default_factory=list,
        description="Trajectoire complète de l'agent"
    )
    
    # Métriques détaillées
    performance_metrics: Dict[str, Any] = Field(
        default_factory=dict,
        description="Métriques de performance détaillées"
    )
    
    @property
    def average_reward_per_step(self) -> float:
        """Récompense moyenne par step"""
        return self.total_reward / max(self.steps_taken, 1)
    
    @property
    def exploration_ratio(self) -> float:
        """Ratio d'exploration (cellules uniques / total visitées)"""
        return self.unique_cells_discovered / max(self.visited_cells_count, 1)

class SystemPerformance(BaseModel):
    """
    Performance globale du système multi-agents
    """
    session_id: str = Field(..., description="ID de la session")
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")
    
    # Exploration globale
    final_coverage: float = Field(0.0, ge=0.0, le=1.0, description="Couverture finale")
    total_explored_cells: int = Field(0, ge=0, description="Cellules explorées totales")
    exploration_time: float = Field(0.0, ge=0.0, description="Temps d'exploration total (s)")
    exploration_speed: float = Field(0.0, ge=0.0, description="Vitesse d'exploration (cellules/s)")
    
    # Coordination
    coordination_efficiency: float = Field(0.0, ge=0.0, le=1.0, description="Efficacité de coordination")
    total_collisions: int = Field(0, ge=0, description="Collisions totales")
    total_redundancy: int = Field(0, ge=0, description="Redondance totale")
    communication_overhead: float = Field(0.0, ge=0.0, description="Surcharge de communication")
    
    # Performance des agents
    agent_performances: List[AgentPerformance] = Field(
        default_factory=list,
        description="Performances individuelles des agents"
    )
    
    # Équilibre de charge
    load_balance: float = Field(0.0, ge=0.0, le=1.0, description="Équilibre de charge entre agents")
    efficiency_std: float = Field(0.0, ge=0.0, description="Écart-type des efficacités agents")
    
    # Scores composites
    overall_score: float = Field(0.0, ge=0.0, description="Score global de performance")
    exploration_score: float = Field(0.0, ge=0.0, description="Score d'exploration")
    coordination_score: float = Field(0.0, ge=0.0, description="Score de coordination")
    efficiency_score: float = Field(0.0, ge=0.0, description="Score d'efficacité")
    
    @property
    def average_agent_efficiency(self) -> float:
        """Efficacité moyenne des agents"""
        if not self.agent_performances:
            return 0.0
        return sum(agent.efficiency for agent in self.agent_performances) / len(self.agent_performances)
    
    @property
    def best_agent_id(self) -> Optional[int]:
        """ID du meilleur agent"""
        if not self.agent_performances:
            return None
        return max(self.agent_performances, key=lambda x: x.efficiency).agent_id

class DatabaseStats(BaseModel):
    """
    Statistiques de la base de données
    """
    database_name: str = Field(..., description="Nom de la base de données")
    timestamp: datetime = Field(default_factory=datetime.now, description="Horodatage")
    
    # Compteurs
    total_sessions: int = Field(0, ge=0, description="Nombre total de sessions")
    total_metrics: int = Field(0, ge=0, description="Nombre total de métriques")
    total_agents_data: int = Field(0, ge=0, description="Nombre total de données agents")
    total_coordination_data: int = Field(0, ge=0, description="Nombre total de données coordination")
    
    # Taille des données
    total_size_mb: float = Field(0.0, ge=0.0, description="Taille totale des données (MB)")
    avg_session_size_mb: float = Field(0.0, ge=0.0, description="Taille moyenne par session (MB)")
    
    # Performance
    connection_status: str = Field("unknown", description="Statut de connexion")
    query_performance: Dict[str, float] = Field(
        default_factory=dict,
        description="Performance des requêtes (ms)"
    )
    
    # Collections détaillées
    collections: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Statistiques détaillées par collection"
    )

class ExportConfig(BaseModel):
    """
    Configuration pour l'export de données
    """
    session_id: str = Field(..., description="ID de la session à exporter")
    include_metrics: bool = Field(True, description="Inclure les métriques détaillées")
    include_agents: bool = Field(True, description="Inclure les données agents")
    include_coordination: bool = Field(True, description="Inclure les données coordination")
    include_environment: bool = Field(True, description="Inclure la configuration environnement")
    format: str = Field("json", description="Format d'export (json, csv, parquet)")
    compression: bool = Field(False, description="Activer la compression")
    
    @validator('format')
    def validate_format(cls, v):
        allowed_formats = ['json', 'csv', 'parquet']
        if v not in allowed_formats:
            raise ValueError(f"Format must be one of {allowed_formats}")
        return v

# Modèles utilitaires pour la sérialisation
class NumpyArray(BaseModel):
    """Wrapper pour les tableaux NumPy pour la sérialisation JSON"""
    data: List[Any]
    dtype: str
    shape: Tuple[int, ...]
    
    @classmethod
    def from_numpy(cls, array: np.ndarray):
        """Créer à partir d'un tableau NumPy"""
        return cls(
            data=array.tolist(),
            dtype=str(array.dtype),
            shape=array.shape
        )
    
    def to_numpy(self) -> np.ndarray:
        """Convertir en tableau NumPy"""
        return np.array(self.data, dtype=self.dtype).reshape(self.shape)

class MatrixState(BaseModel):
    """État complet d'une matrice 3D pour la sérialisation"""
    grid: NumpyArray
    dimensions: Tuple[int, int, int]
    obstacle_positions: List[Tuple[int, int, int]]
    explored_positions: List[Tuple[int, int, int]]
    unknown_positions: List[Tuple[int, int, int]]
    
    @classmethod
    def from_matrix_manager(cls, matrix_manager):
        """Créer à partir d'un Matrix3DManager"""
        grid_np = NumpyArray.from_numpy(matrix_manager.grid)
        
        # Extraire les positions
        obstacle_indices = np.where(matrix_manager.grid == CellStatus.OBSTACLE)[0]
        explored_indices = np.where(matrix_manager.grid == CellStatus.FREE)[0]
        unknown_indices = np.where(matrix_manager.grid == CellStatus.UNKNOWN)[0]
        
        return cls(
            grid=grid_np,
            dimensions=(matrix_manager.width, matrix_manager.height, matrix_manager.depth),
            obstacle_positions=[matrix_manager.index_to_pos(i) for i in obstacle_indices],
            explored_positions=[matrix_manager.index_to_pos(i) for i in explored_indices],
            unknown_positions=[matrix_manager.index_to_pos(i) for i in unknown_indices]
        )

# Fonctions utilitaires
def create_default_config() -> Dict[str, Any]:
    """Créer une configuration par défaut complète"""
    return {
        "environment": Matrix3DConfig(
            width=8,
            height=8,
            depth=3,
            obstacle_density=0.15,
            vision_range=1
        ).dict(),
        "agents": [
            RLAgentConfig(
                agent_id=i,
                learning_rate=0.1,
                exploration_rate=0.3
            ).dict() for i in range(3)
        ],
        "multi_agent": MultiAgentConfig(
            num_agents=3,
            coordination_strategy=CoordinationStrategy.VORONOI
        ).dict(),
        "training": TrainingConfig().dict(),
        "reward": RewardConfig().dict(),
        "database": DatabaseConfig().dict(),
        "visualization": VisualizationConfig().dict()
    }

def validate_config(config: Dict[str, Any]) -> List[str]:
    """
    Valider une configuration complète
    
    Args:
        config: Configuration à valider
        
    Returns:
        Liste des erreurs de validation
    """
    errors = []
    
    try:
        # Valider la configuration de l'environnement
        Matrix3DConfig(**config.get('environment', {}))
    except Exception as e:
        errors.append(f"Environment config: {e}")
    
    try:
        # Valider la configuration multi-agents
        multi_agent_config = MultiAgentConfig(**config.get('multi_agent', {}))
        
        # Valider les agents
        agents_config = config.get('agents', [])
        if len(agents_config) != multi_agent_config.num_agents:
            errors.append(f"Agent count mismatch: {len(agents_config)} vs {multi_agent_config.num_agents}")
        
        for i, agent_config in enumerate(agents_config):
            try:
                RLAgentConfig(**agent_config)
            except Exception as e:
                errors.append(f"Agent {i} config: {e}")
                
    except Exception as e:
        errors.append(f"Multi-agent config: {e}")
    
    # Valider les autres configurations
    for config_name, config_class in [
        ('training', TrainingConfig),
        ('reward', RewardConfig),
        ('database', DatabaseConfig),
        ('visualization', VisualizationConfig)
    ]:
        try:
            config_class(**config.get(config_name, {}))
        except Exception as e:
            errors.append(f"{config_name} config: {e}")
    
    return errors

# Types pour les réponses d'API
class APIResponse(BaseModel):
    """Réponse standard d'API"""
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    errors: Optional[List[str]] = None

class SessionListResponse(BaseModel):
    """Réponse pour la liste des sessions"""
    sessions: List[ExplorationSession]
    total_count: int
    page: int
    page_size: int

class MetricsResponse(BaseModel):
    """Réponse pour les métriques"""
    session_id: str
    metrics: List[StepMetrics]
    summary: Dict[str, Any]

if __name__ == "__main__":
    # Tests des modèles de données
    print("🧪 Test des modèles de données...")
    
    # Test de création de configuration
    config = create_default_config()
    print("✅ Configuration par défaut créée")
    
    # Test de validation
    errors = validate_config(config)
    if errors:
        print(f"❌ Erreurs de validation: {errors}")
    else:
        print("✅ Configuration validée avec succès")
    
    # Test de création de session
    session = ExplorationSession(
        session_id="test_session_123",
        environment_config=Matrix3DConfig(width=5, height=5, depth=2),
        agents_config=[RLAgentConfig(agent_id=0)],
        multi_agent_config=MultiAgentConfig(num_agents=1),
        training_config=TrainingConfig(),
        reward_config=RewardConfig(),
        initial_state=EnvironmentState(),
        final_state=EnvironmentState(),
        performance_metrics={},
        total_steps=100,
        final_coverage=0.8,
        status=ExplorationStatus.COMPLETED
    )
    print("✅ Session de test créée")
    
    print("🎉 Tous les tests des modèles de données passés!")