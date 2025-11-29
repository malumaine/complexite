import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
from datetime import datetime
import time
from threading import Thread, Lock
import queue
import warnings

# Import des modules locaux
from src.core.matrix_3d_manager import Matrix3DManager
from src.core.multi_robot_coordinator import MultiRobotCoordinator
from src.database.data_models import (
    CellStatus, ExplorationStatus, CoordinationStrategy,
    EnvironmentState, AgentState, CoordinationState
)

class RealTime3DViewer:
    """
    Visualisateur 3D temps-réel pour l'exploration multi-agents
    Affichage interactif de l'état de l'exploration, des agents et de la coordination
    """
    
    def __init__(self, matrix_manager: Matrix3DManager, update_interval: float = 2.0):
        """
        Initialise le visualisateur 3D temps-réel
        
        Args:
            matrix_manager: Gestionnaire de la matrice 3D
            update_interval: Intervalle de mise à jour en secondes
        """
        self.matrix_manager = matrix_manager
        self.update_interval = update_interval
        
        # État de la visualisation
        self.is_running = False
        self.current_figure = None
        self.animation_data = []
        self.agent_trajectories = {}
        
        # Données historiques pour les animations
        self.history_steps = 50  # Nombre de steps à garder en historique
        self.position_history = {agent_id: [] for agent_id in range(10)}  # Support jusqu'à 10 agents
        
        # Configuration de visualisation
        self.colors = {
            'unknown': 'lightgray',
            'explored': 'lightgreen',
            'obstacle': 'red',
            'agent': 'blue',
            'agent_current': 'darkblue',
            'agent_target': 'purple',
            'frontier': 'orange',
            'trajectory': 'lightblue',
            'zone_voronoi': 'yellow',
            'collision': 'magenta'
        }
        
        self.marker_sizes = {
            'unknown': 2,
            'explored': 3,
            'obstacle': 4,
            'agent': 8,
            'agent_current': 10,
            'agent_target': 6,
            'frontier': 5
        }
        
        self.opacities = {
            'unknown': 0.3,
            'explored': 0.6,
            'obstacle': 0.8,
            'agent': 1.0,
            'trajectory': 0.4,
            'zone': 0.2
        }
        
        # Threading pour les mises à jour temps-réel
        self.update_queue = queue.Queue()
        self.visualization_lock = Lock()
        self.update_thread = None
        
        print(f"🎮 Visualisateur 3D initialisé - Matrice {matrix_manager.width}x{matrix_manager.height}x{matrix_manager.depth}")

    def create_static_3d_plot(self, 
                            agent_positions: List[int] = None,
                            agent_targets: Dict[int, int] = None,
                            frontier_cells: List[int] = None,
                            title: str = "Exploration 3D",
                            show_trajectories: bool = True,
                            show_zones: bool = False,
                            assigned_zones: Dict[int, List[int]] = None) -> go.Figure:
        """
        Créer un plot 3D statique de l'état actuel de l'exploration
        
        Args:
            agent_positions: Positions actuelles des agents
            agent_targets: Cibles des agents
            frontier_cells: Cellules frontières
            title: Titre du graphique
            show_trajectories: Afficher les trajectoires des agents
            show_zones: Afficher les zones assignées
            assigned_zones: Zones assignées aux agents
            
        Returns:
            Figure Plotly interactive
        """
        with self.visualization_lock:
            fig = go.Figure()
            
            # 1. Ajouter les cellules explorées
            explored_data = self._get_explored_cells_data()
            if explored_data:
                fig.add_trace(explored_data)
            
            # 2. Ajouter les obstacles
            obstacle_data = self._get_obstacle_cells_data()
            if obstacle_data:
                fig.add_trace(obstacle_data)
            
            # 3. Ajouter les cellules inconnues (optionnel)
            unknown_data = self._get_unknown_cells_data()
            if unknown_data:
                fig.add_trace(unknown_data)
            
            # 4. Ajouter les cellules frontières
            if frontier_cells:
                frontier_data = self._get_frontier_cells_data(frontier_cells)
                if frontier_data:
                    fig.add_trace(frontier_data)
            
            # 5. Ajouter les agents
            if agent_positions:
                agents_data = self._get_agents_data(agent_positions, agent_targets)
                for agent_trace in agents_data:
                    fig.add_trace(agent_trace)
                
                # 6. Ajouter les trajectoires
                if show_trajectories:
                    trajectories_data = self._get_trajectories_data(agent_positions)
                    for trajectory_trace in trajectories_data:
                        fig.add_trace(trajectory_trace)
            
            # 7. Ajouter les zones assignées
            if show_zones and assigned_zones:
                zones_data = self._get_zones_data(assigned_zones)
                for zone_trace in zones_data:
                    fig.add_trace(zone_trace)
            
            # Mise en page
            fig = self._apply_layout_config(fig, title)
            
            self.current_figure = fig
            return fig

    def create_animated_3d_plot(self, 
                              history_data: List[Dict[str, Any]],
                              title: str = "Animation Exploration 3D") -> go.Figure:
        """
        Créer une animation 3D de l'historique d'exploration
        
        Args:
            history_data: Données historiques des steps
            title: Titre de l'animation
            
        Returns:
            Figure Plotly avec animation
        """
        if not history_data:
            return self.create_static_3d_plot(title=title)
        
        frames = []
        steps = len(history_data)
        
        for step, data in enumerate(history_data):
            agent_positions = data.get('agent_positions', [])
            explored_cells = data.get('explored_cells', [])
            
            frame_data = []
            
            # Cellules explorées à ce step
            if explored_cells:
                explored_points = [self.matrix_manager.index_to_pos(i) for i in explored_cells]
                x_e, y_e, z_e = zip(*explored_points) if explored_points else ([], [], [])
                
                frame_data.append(go.Scatter3d(
                    x=x_e, y=y_e, z=z_e,
                    mode='markers',
                    marker=dict(
                        size=self.marker_sizes['explored'],
                        color=self.colors['explored'],
                        opacity=self.opacities['explored'],
                        symbol='square'
                    ),
                    name=f'Exploré Step {step}',
                    showlegend=False
                ))
            
            # Agents à ce step
            if agent_positions:
                agent_points = [self.matrix_manager.index_to_pos(i) for i in agent_positions]
                x_a, y_a, z_a = zip(*agent_points) if agent_points else ([], [], [])
                
                frame_data.append(go.Scatter3d(
                    x=x_a, y=y_a, z=z_a,
                    mode='markers',
                    marker=dict(
                        size=self.marker_sizes['agent'],
                        color=self.colors['agent'],
                        opacity=self.opacities['agent'],
                        symbol='circle'
                    ),
                    name=f'Agents Step {step}',
                    showlegend=False
                ))
            
            frames.append(go.Frame(
                data=frame_data,
                name=f"frame_{step}",
                traces=list(range(len(frame_data)))
            )
        
        # Créer la figure de base
        fig = go.Figure(
            data=frames[0].data if frames else [],
            frames=frames
        )
        
        # Ajouter les contrôles d'animation
        fig.update_layout(
            title=title,
            updatemenus=[{
                "type": "buttons",
                "buttons": [
                    {
                        "label": "▶️ Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": 500, "redraw": True},
                            "fromcurrent": True,
                            "mode": "immediate"
                        }]
                    },
                    {
                        "label": "⏸️ Pause", 
                        "method": "animate",
                        "args": [[None], {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate"
                        }]
                    }
                ]
            }],
            sliders=[{
                "steps": [
                    {
                        "args": [[f"frame_{i}"], {
                            "frame": {"duration": 500, "redraw": True},
                            "mode": "immediate"
                        }],
                        "label": f"Step {i}",
                        "method": "animate"
                    }
                    for i in range(steps)
                ],
                "transition": {"duration": 0},
                "x": 0.1, "y": 0,
                "len": 0.9
            }]
        )
        
        # Appliquer la configuration de layout
        fig = self._apply_layout_config(fig, title)
        
        return fig

    def create_comparison_plot(self, 
                             sessions_data: List[Dict[str, Any]],
                             title: str = "Comparaison des Sessions") -> go.Figure:
        """
        Créer un plot de comparaison entre différentes sessions
        
        Args:
            sessions_data: Données de plusieurs sessions
            title: Titre du graphique
            
        Returns:
            Figure Plotly avec comparaison
        """
        fig = make_subplots(
            rows=2, cols=2,
            specs=[
                [{"type": "scatter3d"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "scatter"}]
            ],
            subplot_titles=(
                "Exploration 3D Finale",
                "Progression de la Couverture",
                "Performance des Agents", 
                "Efficacité de Coordination"
            ),
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        colors = px.colors.qualitative.Set1
        
        for i, session_data in enumerate(sessions_data):
            color = colors[i % len(colors)]
            session_name = session_data.get('name', f'Session {i+1}')
            
            # Graphique 3D (en haut à gauche)
            if i == 0:  # Afficher seulement la première session en 3D
                self._add_session_3d_to_subplot(fig, session_data, session_name, row=1, col=1)
            
            # Progression de la couverture (en haut à droite)
            self._add_coverage_progression_to_subplot(fig, session_data, session_name, color, row=1, col=2)
            
            # Performance des agents (en bas à gauche)
            self._add_agent_performance_to_subplot(fig, session_data, session_name, color, row=2, col=1)
            
            # Efficacité de coordination (en bas à droite)
            self._add_coordination_efficiency_to_subplot(fig, session_data, session_name, color, row=2, col=2)
        
        # Mise en page finale
        fig.update_layout(
            title=title,
            height=800,
            showlegend=True,
            template='plotly_white'
        )
        
        return fig

    def start_realtime_updates(self, coordinator: MultiRobotCoordinator):
        """
        Démarrer les mises à jour temps-réel
        
        Args:
            coordinator: Coordinateur à surveiller
        """
        if self.is_running:
            print("⚠️ Visualisateur déjà en cours d'exécution")
            return
        
        self.is_running = True
        self.coordinator = coordinator
        
        # Démarrer le thread de mise à jour
        self.update_thread = Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()
        
        print("🔄 Mises à jour temps-réel démarrées")

    def stop_realtime_updates(self):
        """Arrêter les mises à jour temps-réel"""
        self.is_running = False
        if self.update_thread:
            self.update_thread.join(timeout=1.0)
        print("⏹️ Mises à jour temps-réel arrêtées")

    def _update_loop(self):
        """Boucle de mise à jour temps-réel"""
        while self.is_running:
            try:
                # Récupérer l'état actuel
                agent_positions = [agent.position for agent in self.coordinator.agents]
                frontier_cells = list(self.matrix_manager.find_frontier_cells())
                agent_targets = self.coordinator.agent_targets
                
                # Mettre à jour l'historique des positions
                for i, pos in enumerate(agent_positions):
                    if i in self.position_history:
                        self.position_history[i].append(pos)
                        # Garder seulement les N dernières positions
                        if len(self.position_history[i]) > self.history_steps:
                            self.position_history[i].pop(0)
                
                # Créer la mise à jour
                update_data = {
                    'timestamp': time.time(),
                    'agent_positions': agent_positions,
                    'agent_targets': agent_targets,
                    'frontier_cells': frontier_cells,
                    'coverage_rate': self.matrix_manager.get_exploration_stats()['coverage_rate']
                }
                
                # Mettre en queue pour traitement
                self.update_queue.put(update_data)
                
                time.sleep(self.update_interval)
                
            except Exception as e:
                print(f"❌ Erreur dans la boucle de mise à jour: {e}")
                time.sleep(1)  # Attendre avant de réessayer

    def get_latest_visualization(self) -> Optional[go.Figure]:
        """
        Obtenir la dernière visualisation mise à jour
        
        Returns:
            Dernière figure Plotly ou None
        """
        try:
            # Vider la queue pour obtenir la dernière mise à jour
            latest_data = None
            while not self.update_queue.empty():
                latest_data = self.update_queue.get_nowait()
            
            if latest_data:
                return self.create_static_3d_plot(
                    agent_positions=latest_data['agent_positions'],
                    agent_targets=latest_data['agent_targets'],
                    frontier_cells=latest_data['frontier_cells'],
                    title=f"Exploration 3D Temps-Réel - Couverture: {latest_data['coverage_rate']:.1%}"
                )
            
        except Exception as e:
            print(f"❌ Erreur lors de la récupération de la visualisation: {e}")
        
        return self.current_figure

    def _get_explored_cells_data(self) -> Optional[go.Scatter3d]:
        """Obtenir les données des cellules explorées"""
        explored_indices = np.where(self.matrix_manager.grid == CellStatus.FREE)[0]
        
        if len(explored_indices) == 0:
            return None
        
        explored_points = [self.matrix_manager.index_to_pos(i) for i in explored_indices]
        x_e, y_e, z_e = zip(*explored_points)
        
        return go.Scatter3d(
            x=x_e, y=y_e, z=z_e,
            mode='markers',
            marker=dict(
                size=self.marker_sizes['explored'],
                color=self.colors['explored'],
                opacity=self.opacities['explored'],
                symbol='square',
                line=dict(width=0)
            ),
            name='Zones Explorées',
            hovertemplate=(
                '<b>Exploré</b><br>' +
                'Position: (%{x}, %{y}, %{z})<br>' +
                '<extra></extra>'
            )
        )

    def _get_obstacle_cells_data(self) -> Optional[go.Scatter3d]:
        """Obtenir les données des obstacles"""
        obstacle_indices = np.where(self.matrix_manager.grid == CellStatus.OBSTACLE)[0]
        
        if len(obstacle_indices) == 0:
            return None
        
        obstacle_points = [self.matrix_manager.index_to_pos(i) for i in obstacle_indices]
        x_o, y_o, z_o = zip(*obstacle_points)
        
        return go.Scatter3d(
            x=x_o, y=y_o, z=z_o,
            mode='markers',
            marker=dict(
                size=self.marker_sizes['obstacle'],
                color=self.colors['obstacle'],
                opacity=self.opacities['obstacle'],
                symbol='square',
                line=dict(width=0)
            ),
            name='Obstacles',
            hovertemplate=(
                '<b>Obstacle</b><br>' +
                'Position: (%{x}, %{y}, %{z})<br>' +
                '<extra></extra>'
            )
        )

    def _get_unknown_cells_data(self) -> Optional[go.Scatter3d]:
        """Obtenir les données des cellules inconnues"""
        unknown_indices = np.where(self.matrix_manager.grid == CellStatus.UNKNOWN)[0]
        
        if len(unknown_indices) == 0:
            return None
        
        unknown_points = [self.matrix_manager.index_to_pos(i) for i in unknown_indices]
        x_u, y_u, z_u = zip(*unknown_points)
        
        return go.Scatter3d(
            x=x_u, y=y_u, z=z_u,
            mode='markers',
            marker=dict(
                size=self.marker_sizes['unknown'],
                color=self.colors['unknown'],
                opacity=self.opacities['unknown'],
                symbol='square',
                line=dict(width=0)
            ),
            name='Zones Inconnues',
            hovertemplate=(
                '<b>Inconnu</b><br>' +
                'Position: (%{x}, %{y}, %{z})<br>' +
                '<extra></extra>'
            )
        )

    def _get_frontier_cells_data(self, frontier_cells: List[int]) -> Optional[go.Scatter3d]:
        """Obtenir les données des cellules frontières"""
        if not frontier_cells:
            return None
        
        frontier_points = [self.matrix_manager.index_to_pos(i) for i in frontier_cells]
        x_f, y_f, z_f = zip(*frontier_points)
        
        return go.Scatter3d(
            x=x_f, y=y_f, z=z_f,
            mode='markers',
            marker=dict(
                size=self.marker_sizes['frontier'],
                color=self.colors['frontier'],
                opacity=self.opacities['explored'],  # Même opacité que les explorées
                symbol='diamond',
                line=dict(width=1, color='darkorange')
            ),
            name='Cellules Frontières',
            hovertemplate=(
                '<b>Frontière</b><br>' +
                'Position: (%{x}, %{y}, %{z})<br>' +
                '<extra></extra>'
            )
        )

    def _get_agents_data(self, 
                        agent_positions: List[int],
                        agent_targets: Dict[int, int] = None) -> List[go.Scatter3d]:
        """Obtenir les données des agents"""
        traces = []
        
        for i, position in enumerate(agent_positions):
            pos_3d = self.matrix_manager.index_to_pos(position)
            
            # Agent principal
            traces.append(go.Scatter3d(
                x=[pos_3d[0]], y=[pos_3d[1]], z=[pos_3d[2]],
                mode='markers+text',
                marker=dict(
                    size=self.marker_sizes['agent_current'],
                    color=self.colors['agent_current'],
                    opacity=self.opacities['agent'],
                    symbol='circle',
                    line=dict(width=2, color='darkblue')
                ),
                text=[f'A{i}'],
                textposition="middle center",
                name=f'Agent {i}',
                hovertemplate=(
                    f'<b>Agent {i}</b><br>' +
                    f'Position: ({pos_3d[0]}, {pos_3d[1]}, {pos_3d[2]})<br>' +
                    '<extra></extra>'
                )
            ))
            
            # Cible de l'agent (si disponible)
            if agent_targets and i in agent_targets:
                target_pos = self.matrix_manager.index_to_pos(agent_targets[i])
                traces.append(go.Scatter3d(
                    x=[target_pos[0]], y=[target_pos[1]], z=[target_pos[2]],
                    mode='markers',
                    marker=dict(
                        size=self.marker_sizes['agent_target'],
                        color=self.colors['agent_target'],
                        opacity=self.opacities['agent'],
                        symbol='x',
                        line=dict(width=2, color='purple')
                    ),
                    name=f'Cible Agent {i}',
                    showlegend=False,
                    hovertemplate=(
                        f'<b>Cible Agent {i}</b><br>' +
                        f'Position: ({target_pos[0]}, {target_pos[1]}, {target_pos[2]})<br>' +
                        '<extra></extra>'
                    )
                ))
        
        return traces

    def _get_trajectories_data(self, agent_positions: List[int]) -> List[go.Scatter3d]:
        """Obtenir les données des trajectoires des agents"""
        traces = []
        
        for i, current_pos in enumerate(agent_positions):
            if i in self.position_history and len(self.position_history[i]) > 1:
                trajectory_points = [self.matrix_manager.index_to_pos(pos) for pos in self.position_history[i]]
                x_t, y_t, z_t = zip(*trajectory_points)
                
                traces.append(go.Scatter3d(
                    x=x_t, y=y_t, z=z_t,
                    mode='lines',
                    line=dict(
                        width=3,
                        color=self.colors['trajectory']
                    ),
                    opacity=self.opacities['trajectory'],
                    name=f'Trajectoire Agent {i}',
                    showlegend=False,
                    hovertemplate=(
                        f'<b>Trajectoire Agent {i}</b><br>' +
                        f'Points: {len(trajectory_points)}<br>' +
                        '<extra></extra>'
                    )
                ))
        
        return traces

    def _get_zones_data(self, assigned_zones: Dict[int, List[int]]) -> List[go.Scatter3d]:
        """Obtenir les données des zones assignées"""
        traces = []
        colors = px.colors.qualitative.Set3
        
        for agent_id, zone_cells in assigned_zones.items():
            if not zone_cells:
                continue
                
            zone_points = [self.matrix_manager.index_to_pos(cell) for cell in zone_cells]
            x_z, y_z, z_z = zip(*zone_points)
            
            color = colors[agent_id % len(colors)]
            
            traces.append(go.Scatter3d(
                x=x_z, y=y_z, z=z_z,
                mode='markers',
                marker=dict(
                    size=2,
                    color=color,
                    opacity=self.opacities['zone'],
                    symbol='square'
                ),
                name=f'Zone Agent {agent_id}',
                hovertemplate=(
                    f'<b>Zone Agent {agent_id}</b><br>' +
                    f'Cellules: {len(zone_cells)}<br>' +
                    '<extra></extra>'
                )
            ))
        
        return traces

    def _apply_layout_config(self, fig: go.Figure, title: str) -> go.Figure:
        """Appliquer la configuration de layout à une figure"""
        fig.update_layout(
            title=dict(
                text=title,
                x=0.5,
                xanchor='center',
                font=dict(size=20, color='darkblue')
            ),
            scene=dict(
                xaxis=dict(
                    title='X',
                    range=[0, self.matrix_manager.width],
                    gridcolor='lightgray',
                    backgroundcolor='rgba(240, 240, 240, 0.1)',
                    showspikes=False
                ),
                yaxis=dict(
                    title='Y',
                    range=[0, self.matrix_manager.height],
                    gridcolor='lightgray',
                    backgroundcolor='rgba(240, 240, 240, 0.1)',
                    showspikes=False
                ),
                zaxis=dict(
                    title='Z (Étages)',
                    range=[0, self.matrix_manager.depth],
                    gridcolor='lightgray',
                    backgroundcolor='rgba(240, 240, 240, 0.1)',
                    showspikes=False
                ),
                aspectmode='cube',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                ),
                annotations=[]
            ),
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='black',
                borderwidth=1
            ),
            height=700,
            margin=dict(l=0, r=0, b=0, t=50),
            template='plotly_white'
        )
        
        return fig

    def _add_session_3d_to_subplot(self, fig: go.Figure, session_data: Dict[str, Any], 
                                 session_name: str, row: int, col: int):
        """Ajouter une visualisation 3D de session au subplot"""
        # Implémentation simplifiée pour la démonstration
        final_state = session_data.get('final_state', {})
        explored_cells = final_state.get('explored_cells', [])
        
        if explored_cells:
            # Convertir en positions 3D (simulation)
            x, y, z = [], [], []
            for cell in explored_cells[:100]:  # Limiter pour la performance
                # Simulation de conversion d'index vers position 3D
                x.append(cell % 10)
                y.append((cell // 10) % 10)
                z.append(cell // 100)
            
            fig.add_trace(
                go.Scatter3d(
                    x=x, y=y, z=z,
                    mode='markers',
                    marker=dict(size=2, color='lightgreen'),
                    name=f'{session_name} - Exploré'
                ),
                row=row, col=col
            )

    def _add_coverage_progression_to_subplot(self, fig: go.Figure, session_data: Dict[str, Any],
                                           session_name: str, color: str, row: int, col: int):
        """Ajouter la progression de couverture au subplot"""
        metrics = session_data.get('metrics', [])
        if metrics:
            steps = [m.get('step', 0) for m in metrics]
            coverage = [m.get('global_coverage', 0) for m in metrics]
            
            fig.add_trace(
                go.Scatter(
                    x=steps, y=coverage,
                    mode='lines',
                    line=dict(color=color, width=2),
                    name=session_name
                ),
                row=row, col=col
            )
            
            fig.update_xaxes(title_text='Step', row=row, col=col)
            fig.update_yaxes(title_text='Couverture', row=row, col=col)

    def _add_agent_performance_to_subplot(self, fig: go.Figure, session_data: Dict[str, Any],
                                        session_name: str, color: str, row: int, col: int):
        """Ajouter la performance des agents au subplot"""
        agents_data = session_data.get('agents_data', [])
        if agents_data:
            agent_ids = [a.get('agent_id', 0) for a in agents_data]
            efficiencies = [a.get('efficiency', 0) for a in agents_data]
            
            fig.add_trace(
                go.Scatter(
                    x=agent_ids, y=efficiencies,
                    mode='markers+lines',
                    line=dict(color=color, width=2),
                    marker=dict(size=8, color=color),
                    name=session_name
                ),
                row=row, col=col
            )
            
            fig.update_xaxes(title_text='Agent ID', row=row, col=col)
            fig.update_yaxes(title_text='Efficacité', row=row, col=col)

    def _add_coordination_efficiency_to_subplot(self, fig: go.Figure, session_data: Dict[str, Any],
                                              session_name: str, color: str, row: int, col: int):
        """Ajouter l'efficacité de coordination au subplot"""
        coordination_data = session_data.get('coordination_data', [])
        if coordination_data:
            steps = [c.get('step', 0) for c in coordination_data]
            efficiency = [c.get('efficiency_score', 0) for c in coordination_data]
            
            fig.add_trace(
                go.Scatter(
                    x=steps, y=efficiency,
                    mode='lines',
                    line=dict(color=color, width=2),
                    name=session_name
                ),
                row=row, col=col
            )
            
            fig.update_xaxes(title_text='Step', row=row, col=col)
            fig.update_yaxes(title_text='Efficacité Coordination', row=row, col=col)

    def save_visualization(self, filename: str, format: str = 'html'):
        """
        Sauvegarder la visualisation actuelle
        
        Args:
            filename: Nom du fichier de sortie
            format: Format de sauvegarde ('html', 'png', 'jpeg', 'pdf')
        """
        if self.current_figure is None:
            print("⚠️ Aucune visualisation à sauvegarder")
            return
        
        try:
            if format == 'html':
                self.current_figure.write_html(filename)
            elif format in ['png', 'jpeg', 'pdf', 'svg']:
                self.current_figure.write_image(filename, format=format)
            else:
                print(f"❌ Format non supporté: {format}")
                return
            
            print(f"💾 Visualisation sauvegardée: {filename}")
            
        except Exception as e:
            print(f"❌ Erreur sauvegarde visualisation: {e}")

    def __del__(self):
        """Destructeur - arrêter les mises à jour"""
        self.stop_realtime_updates()


# Fonctions utilitaires pour la visualisation
def create_visualization_demo():
    """Créer une démonstration de visualisation"""
    from src.core.matrix_3d_manager import Matrix3DManager
    
    print("🎮 Démonstration du visualisateur 3D...")
    
    # Créer un environnement de test
    matrix = Matrix3DManager(6, 6, 3, obstacle_density=0.1)
    
    # Créer le visualisateur
    viewer = RealTime3DViewer(matrix)
    
    # Simuler des données d'agents
    agent_positions = [
        matrix.pos_to_index(1, 1, 0),
        matrix.pos_to_index(3, 3, 1),
        matrix.pos_to_index(5, 5, 2)
    ]
    
    agent_targets = {
        0: matrix.pos_to_index(2, 2, 0),
        1: matrix.pos_to_index(4, 4, 1),
        2: matrix.pos_to_index(3, 3, 2)
    }
    
    frontier_cells = list(matrix.find_frontier_cells())
    
    # Créer la visualisation
    fig = viewer.create_static_3d_plot(
        agent_positions=agent_positions,
        agent_targets=agent_targets,
        frontier_cells=frontier_cells,
        title="Démonstration Visualisation 3D",
        show_trajectories=True
    )
    
    # Sauvegarder pour démonstration
    viewer.save_visualization("demo_visualization.html")
    
    print("✅ Démonstration créée avec succès!")
    return fig

if __name__ == "__main__":
    # Exécuter la démonstration
    demo_fig = create_visualization_demo()
    
    # Afficher si dans un environnement interactif
    try:
        demo_fig.show()
    except Exception as e:
        print(f"⚠️ Impossible d'afficher la visualisation: {e}")
        print("📁 La visualisation a été sauvegardée dans 'demo_visualization.html'")