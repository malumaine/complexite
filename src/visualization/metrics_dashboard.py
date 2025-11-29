import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import time
import datetime
from threading import Thread, Lock
import warnings
import json

# Import des modules locaux
from src.core.matrix_3d_manager import Matrix3DManager
from src.core.multi_robot_coordinator import MultiRobotCoordinator
from src.visualization.realtime_3d_viewer import RealTime3DViewer
from src.database.mongo_connector import MongoDBConnector
from src.database.data_models import (
    ExplorationStatus, CoordinationStrategy, RLAlgorithm,
    ExplorationStrategy, SystemPerformance, AgentPerformance
)

class MetricsDashboard:
    """
    Tableau de bord Dash complet pour la surveillance des métriques d'exploration
    Affichage temps-réel des performances, coordination et statistiques
    """
    
    def __init__(self, 
                 matrix_manager: Matrix3DManager,
                 coordinator: MultiRobotCoordinator,
                 mongo_connector: Optional[MongoDBConnector] = None,
                 title: str = "Dashboard Exploration 3D Multi-Agents"):
        """
        Initialise le tableau de bord des métriques
        
        Args:
            matrix_manager: Gestionnaire de la matrice 3D
            coordinator: Coordinateur multi-agents
            mongo_connector: Connecteur MongoDB (optionnel)
            title: Titre du dashboard
        """
        self.matrix_manager = matrix_manager
        self.coordinator = coordinator
        self.mongo_connector = mongo_connector
        self.title = title
        
        # Initialiser le visualisateur 3D
        self.viewer = RealTime3DViewer(matrix_manager)
        
        # État du dashboard
        self.is_running = False
        self.update_interval = 2.0  # secondes
        self.history_length = 100  # nombre de points d'historique
        
        # Données historiques
        self.metrics_history = {
            'timestamp': [],
            'coverage_rate': [],
            'explored_cells': [],
            'total_reward': [],
            'efficiency': [],
            'collisions': [],
            'redundancy': [],
            'communication': []
        }
        
        # Données par agent
        self.agent_metrics_history = {}
        for agent in self.coordinator.agents:
            self.agent_metrics_history[agent.agent_id] = {
                'timestamp': [],
                'reward': [],
                'cells_discovered': [],
                'efficiency': [],
                'exploration_rate': []
            }
        
        # Configuration du style
        self.styles = {
            'header': {
                'backgroundColor': '#2c3e50',
                'color': 'white',
                'padding': '20px',
                'borderRadius': '10px',
                'marginBottom': '20px'
            },
            'card': {
                'backgroundColor': '#ecf0f1',
                'padding': '15px',
                'borderRadius': '8px',
                'boxShadow': '0 4px 6px rgba(0,0,0,0.1)',
                'marginBottom': '15px'
            },
            'metric': {
                'textAlign': 'center',
                'padding': '10px'
            },
            'graph': {
                'backgroundColor': 'white',
                'borderRadius': '8px',
                'padding': '10px'
            }
        }
        
        # Initialiser l'application Dash
        self.app = dash.Dash(
            __name__,
            external_stylesheets=[dbc.themes.BOOTSTRAP],
            title=title
        )
        
        # Configurer la mise en page
        self._setup_layout()
        self._setup_callbacks()
        
        print(f"📊 Dashboard initialisé - {len(self.coordinator.agents)} agents surveillés")

    def _setup_layout(self):
        """Configurer la mise en page du dashboard"""
        self.app.layout = dbc.Container([
            # En-tête
            dbc.Row([
                dbc.Col([
                    html.H1(
                        self.title,
                        style=self.styles['header'],
                        className='text-center'
                    ),
                    html.P(
                        "Surveillance temps-réel de l'exploration 3D multi-agents",
                        className='text-center text-muted mb-4'
                    )
                ])
            ]),
            
            # Contrôles
            dbc.Row([
                dbc.Col([
                    self._create_control_panel()
                ], width=12)
            ], style={'marginBottom': '20px'}),
            
            # Métriques en temps réel
            dbc.Row([
                dbc.Col([self._create_metrics_cards()], width=12)
            ], style={'marginBottom': '20px'}),
            
            # Graphiques principaux
            dbc.Row([
                # Colonne gauche - Graphiques d'exploration
                dbc.Col([
                    self._create_exploration_charts()
                ], width=6),
                
                # Colonne droite - Graphiques de coordination et agents
                dbc.Col([
                    self._create_coordination_charts(),
                    self._create_agents_charts()
                ], width=6)
            ]),
            
            # Visualisation 3D
            dbc.Row([
                dbc.Col([
                    self._create_3d_visualization_section()
                ], width=12)
            ], style={'marginTop': '20px'}),
            
            # Pied de page
            dbc.Row([
                dbc.Col([
                    html.Hr(),
                    html.P(
                        f"Dashboard Exploration 3D - Dernière mise à jour: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                        className='text-center text-muted'
                    )
                ])
            ]),
            
            # Intervalles de mise à jour
            dcc.Interval(
                id='interval-component',
                interval=self.update_interval * 1000,  # en millisecondes
                n_intervals=0
            ),
            
            # Stockage des données
            dcc.Store(id='metrics-store'),
            dcc.Store(id='agents-store')
            
        ], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

    def _create_control_panel(self):
        """Créer le panneau de contrôle"""
        return dbc.Card([
            dbc.CardHeader("🎮 Contrôles de Simulation"),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Button(
                            "▶️ Démarrer Simulation",
                            id="start-button",
                            color="success",
                            className="me-2"
                        ),
                        dbc.Button(
                            "⏸️ Pause",
                            id="pause-button", 
                            color="warning",
                            className="me-2"
                        ),
                        dbc.Button(
                            "🔄 Reset",
                            id="reset-button",
                            color="danger",
                            className="me-2"
                        ),
                    ], width=6),
                    
                    dbc.Col([
                        html.Label("Vitesse de mise à jour:"),
                        dcc.Slider(
                            id='update-speed-slider',
                            min=1,
                            max=10,
                            step=1,
                            value=2,
                            marks={i: f'{i}s' for i in range(1, 11)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], width=6)
                ]),
                
                dbc.Row([
                    dbc.Col([
                        html.Label("Stratégie de Coordination:"),
                        dcc.Dropdown(
                            id='coordination-strategy-dropdown',
                            options=[
                                {'label': 'Voronoi', 'value': 'voronoi'},
                                {'label': 'Enchères', 'value': 'auction'},
                                {'label': 'Centralisée', 'value': 'centralized'}
                            ],
                            value='voronoi',
                            clearable=False
                        )
                    ], width=4),
                    
                    dbc.Col([
                        html.Label("Nombre d'Agents:"),
                        dcc.Slider(
                            id='agents-count-slider',
                            min=1,
                            max=5,
                            step=1,
                            value=len(self.coordinator.agents),
                            marks={i: str(i) for i in range(1, 6)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], width=4),
                    
                    dbc.Col([
                        html.Label("Portée de Vision:"),
                        dcc.Slider(
                            id='vision-range-slider',
                            min=1,
                            max=5,
                            step=1,
                            value=1,
                            marks={i: str(i) for i in range(1, 6)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], width=4)
                ], style={'marginTop': '15px'})
            ])
        ], style=self.styles['card'])

    def _create_metrics_cards(self):
        """Créer les cartes de métriques en temps réel"""
        return dbc.Card([
            dbc.CardHeader("📈 Métriques Temps-Réel"),
            dbc.CardBody([
                dbc.Row([
                    # Couverture
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("🎯 Couverture", className="card-title"),
                                html.H2("0%", id="coverage-metric", className="text-primary"),
                                html.P("Zones explorées", className="card-text")
                            ])
                        ], color="light")
                    ], width=2),
                    
                    # Cellules explorées
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("🧭 Explorées", className="card-title"),
                                html.H2("0", id="explored-metric", className="text-success"),
                                html.P("Cellules découvertes", className="card-text")
                            ])
                        ], color="light")
                    ], width=2),
                    
                    # Efficacité
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("⚡ Efficacité", className="card-title"),
                                html.H2("0.00", id="efficiency-metric", className="text-warning"),
                                html.P("Cellules/step", className="card-text")
                            ])
                        ], color="light")
                    ], width=2),
                    
                    # Collisions
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("🚫 Collisions", className="card-title"),
                                html.H2("0", id="collisions-metric", className="text-danger"),
                                html.P("Collisions détectées", className="card-text")
                            ])
                        ], color="light")
                    ], width=2),
                    
                    # Redondance
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("🔁 Redondance", className="card-title"),
                                html.H2("0", id="redundancy-metric", className="text-info"),
                                html.P("Explorations dupliquées", className="card-text")
                            ])
                        ], color="light")
                    ], width=2),
                    
                    # Steps
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H4("⏱️ Steps", className="card-title"),
                                html.H2("0", id="steps-metric", className="text-secondary"),
                                html.P("Steps effectués", className="card-text")
                            ])
                        ], color="light")
                    ], width=2)
                ])
            ])
        ], style=self.styles['card'])

    def _create_exploration_charts(self):
        """Créer les graphiques d'exploration"""
        return dbc.Card([
            dbc.CardHeader("📊 Exploration Globale"),
            dbc.CardBody([
                dcc.Graph(
                    id='coverage-progression-chart',
                    config={'displayModeBar': True},
                    style={'height': '300px'}
                ),
                dcc.Graph(
                    id='exploration-speed-chart',
                    config={'displayModeBar': True},
                    style={'height': '300px'}
                )
            ])
        ], style=self.styles['card'])

    def _create_coordination_charts(self):
        """Créer les graphiques de coordination"""
        return dbc.Card([
            dbc.CardHeader("🤝 Coordination Multi-Agents"),
            dbc.CardBody([
                dcc.Graph(
                    id='coordination-metrics-chart',
                    config={'displayModeBar': True},
                    style={'height': '300px'}
                ),
                dcc.Graph(
                    id='agent-distribution-chart',
                    config={'displayModeBar': True},
                    style={'height': '300px'}
                )
            ])
        ], style=self.styles['card'])

    def _create_agents_charts(self):
        """Créer les graphiques des performances des agents"""
        return dbc.Card([
            dbc.CardHeader("🤖 Performances des Agents"),
            dbc.CardBody([
                dcc.Graph(
                    id='agent-performance-chart',
                    config={'displayModeBar': True},
                    style={'height': '300px'}
                ),
                dcc.Graph(
                    id='agent-rewards-chart',
                    config={'displayModeBar': True},
                    style={'height': '300px'}
                )
            ])
        ], style=self.styles['card'])

    def _create_3d_visualization_section(self):
        """Créer la section de visualisation 3D"""
        return dbc.Card([
            dbc.CardHeader("🎮 Visualisation 3D Temps-Réel"),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dcc.Graph(
                            id='3d-exploration-plot',
                            config={'displayModeBar': True},
                            style={'height': '500px'}
                        )
                    ], width=8),
                    
                    dbc.Col([
                        html.H5("Options de Visualisation"),
                        dbc.Checklist(
                            id='visualization-options',
                            options=[
                                {'label': ' Afficher trajectoires', 'value': 'trajectories'},
                                {'label': ' Afficher cibles', 'value': 'targets'},
                                {'label': ' Afficher frontières', 'value': 'frontiers'},
                                {'label': ' Afficher zones', 'value': 'zones'}
                            ],
                            value=['trajectories', 'targets', 'frontiers'],
                            switch=True
                        ),
                        html.Hr(),
                        html.H5("Statistiques Agents"),
                        html.Div(id='agent-stats-list')
                    ], width=4)
                ])
            ])
        ], style=self.styles['card'])

    def _setup_callbacks(self):
        """Configurer les callbacks Dash"""
        
        # Callback principal de mise à jour
        @self.app.callback(
            [Output('coverage-metric', 'children'),
             Output('explored-metric', 'children'),
             Output('efficiency-metric', 'children'),
             Output('collisions-metric', 'children'),
             Output('redundancy-metric', 'children'),
             Output('steps-metric', 'children'),
             Output('coverage-progression-chart', 'figure'),
             Output('exploration-speed-chart', 'figure'),
             Output('coordination-metrics-chart', 'figure'),
             Output('agent-distribution-chart', 'figure'),
             Output('agent-performance-chart', 'figure'),
             Output('agent-rewards-chart', 'figure'),
             Output('3d-exploration-plot', 'figure'),
             Output('agent-stats-list', 'children'),
             Output('metrics-store', 'data'),
             Output('agents-store', 'data')],
            [Input('interval-component', 'n_intervals'),
             Input('start-button', 'n_clicks'),
             Input('pause-button', 'n_clicks'),
             Input('reset-button', 'n_clicks')],
            [State('coordination-strategy-dropdown', 'value'),
             State('agents-count-slider', 'value'),
             State('vision-range-slider', 'value'),
             State('visualization-options', 'value'),
             State('metrics-store', 'data'),
             State('agents-store', 'data')]
        )
        def update_dashboard(n_intervals, start_clicks, pause_clicks, reset_clicks,
                           coordination_strategy, agents_count, vision_range,
                           viz_options, stored_metrics, stored_agents):
            """Callback principal de mise à jour du dashboard"""
            
            # Gérer les boutons de contrôle
            ctx = callback_context
            if ctx.triggered:
                trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
                
                if trigger_id == 'start-button':
                    self._start_simulation()
                elif trigger_id == 'pause-button':
                    self._pause_simulation()
                elif trigger_id == 'reset-button':
                    self._reset_simulation()
            
            # Mettre à jour la configuration
            self._update_configuration(coordination_strategy, agents_count, vision_range)
            
            # Récupérer les données actuelles
            current_metrics = self._get_current_metrics()
            agents_data = self._get_agents_data()
            
            # Mettre à jour l'historique
            self._update_metrics_history(current_metrics, agents_data)
            
            # Générer les visualisations
            coverage_fig = self._create_coverage_progression_chart()
            speed_fig = self._create_exploration_speed_chart()
            coordination_fig = self._create_coordination_metrics_chart()
            distribution_fig = self._create_agent_distribution_chart()
            performance_fig = self._create_agent_performance_chart()
            rewards_fig = self._create_agent_rewards_chart()
            three_d_fig = self._create_3d_visualization(viz_options)
            agent_stats = self._create_agent_stats_list()
            
            # Métriques en temps réel
            coverage_metric = f"{current_metrics['coverage_rate']:.1%}"
            explored_metric = f"{current_metrics['explored_cells']}"
            efficiency_metric = f"{current_metrics['efficiency']:.2f}"
            collisions_metric = f"{current_metrics['collisions']}"
            redundancy_metric = f"{current_metrics['redundancy']}"
            steps_metric = f"{current_metrics['total_steps']}"
            
            return (coverage_metric, explored_metric, efficiency_metric,
                   collisions_metric, redundancy_metric, steps_metric,
                   coverage_fig, speed_fig, coordination_fig, distribution_fig,
                   performance_fig, rewards_fig, three_d_fig, agent_stats,
                   current_metrics, agents_data)
        
        # Callback pour la vitesse de mise à jour
        @self.app.callback(
            Output('interval-component', 'interval'),
            [Input('update-speed-slider', 'value')]
        )
        def update_interval(speed_value):
            """Mettre à jour l'intervalle de mise à jour"""
            return speed_value * 1000  # convertir en millisecondes

    def _get_current_metrics(self) -> Dict[str, Any]:
        """Obtenir les métriques courantes"""
        stats = self.matrix_manager.get_exploration_stats()
        coordination_metrics = self.coordinator._calculate_coordination_metrics()
        
        return {
            'timestamp': time.time(),
            'coverage_rate': stats['coverage_rate'],
            'explored_cells': stats['explored'],
            'unknown_cells': stats['unknown'],
            'obstacle_cells': stats['obstacles'],
            'total_cells': stats['total_cells'],
            'efficiency': coordination_metrics.get('coverage_efficiency', 0),
            'collisions': coordination_metrics.get('collision_count', 0),
            'redundancy': coordination_metrics.get('redundancy', 0),
            'communication': coordination_metrics.get('communication_count', 0),
            'avg_agent_distance': coordination_metrics.get('average_inter_agent_distance', 0),
            'load_balance': coordination_metrics.get('load_balance', 0),
            'total_steps': sum(agent.steps_taken for agent in self.coordinator.agents),
            'total_reward': sum(agent.total_reward for agent in self.coordinator.agents)
        }

    def _get_agents_data(self) -> Dict[int, Dict[str, Any]]:
        """Obtenir les données des agents"""
        agents_data = {}
        for agent in self.coordinator.agents:
            agents_data[agent.agent_id] = {
                'agent_id': agent.agent_id,
                'position': agent.position,
                'total_reward': agent.total_reward,
                'cells_discovered': agent.cells_discovered,
                'steps_taken': agent.steps_taken,
                'efficiency': agent.cells_discovered / max(agent.steps_taken, 1),
                'exploration_rate': agent.exploration_rate,
                'visited_cells_count': len(agent.visited_cells),
                'q_table_size': len(agent.q_table)
            }
        return agents_data

    def _update_metrics_history(self, current_metrics: Dict[str, Any], agents_data: Dict[int, Dict[str, Any]]):
        """Mettre à jour l'historique des métriques"""
        timestamp = datetime.datetime.now()
        
        # Métriques globales
        self.metrics_history['timestamp'].append(timestamp)
        self.metrics_history['coverage_rate'].append(current_metrics['coverage_rate'])
        self.metrics_history['explored_cells'].append(current_metrics['explored_cells'])
        self.metrics_history['total_reward'].append(current_metrics['total_reward'])
        self.metrics_history['efficiency'].append(current_metrics['efficiency'])
        self.metrics_history['collisions'].append(current_metrics['collisions'])
        self.metrics_history['redundancy'].append(current_metrics['redundancy'])
        self.metrics_history['communication'].append(current_metrics['communication'])
        
        # Garder seulement les N derniers points
        for key in self.metrics_history:
            if len(self.metrics_history[key]) > self.history_length:
                self.metrics_history[key].pop(0)
        
        # Métriques par agent
        for agent_id, agent_data in agents_data.items():
            if agent_id not in self.agent_metrics_history:
                self.agent_metrics_history[agent_id] = {
                    'timestamp': [], 'reward': [], 'cells_discovered': [],
                    'efficiency': [], 'exploration_rate': []
                }
            
            self.agent_metrics_history[agent_id]['timestamp'].append(timestamp)
            self.agent_metrics_history[agent_id]['reward'].append(agent_data['total_reward'])
            self.agent_metrics_history[agent_id]['cells_discovered'].append(agent_data['cells_discovered'])
            self.agent_metrics_history[agent_id]['efficiency'].append(agent_data['efficiency'])
            self.agent_metrics_history[agent_id]['exploration_rate'].append(agent_data['exploration_rate'])
            
            # Garder seulement les N derniers points
            for key in self.agent_metrics_history[agent_id]:
                if len(self.agent_metrics_history[agent_id][key]) > self.history_length:
                    self.agent_metrics_history[agent_id][key].pop(0)

    def _create_coverage_progression_chart(self) -> go.Figure:
        """Créer le graphique de progression de la couverture"""
        if not self.metrics_history['timestamp']:
            return go.Figure()
        
        fig = go.Figure()
        
        # Couverture globale
        fig.add_trace(go.Scatter(
            x=self.metrics_history['timestamp'],
            y=self.metrics_history['coverage_rate'],
            mode='lines',
            name='Couverture',
            line=dict(color='#2ecc71', width=3),
            hovertemplate='<b>Couverture</b>: %{y:.1%}<br>%{x}<extra></extra>'
        ))
        
        # Cellules explorées (axe secondaire)
        fig.add_trace(go.Scatter(
            x=self.metrics_history['timestamp'],
            y=self.metrics_history['explored_cells'],
            mode='lines',
            name='Cellules Explorées',
            line=dict(color='#3498db', width=2),
            yaxis='y2',
            hovertemplate='<b>Explorées</b>: %{y}<br>%{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Progression de l\'Exploration',
            xaxis=dict(title='Temps'),
            yaxis=dict(
                title='Taux de Couverture',
                tickformat='.0%',
                range=[0, 1]
            ),
            yaxis2=dict(
                title='Cellules Explorées',
                overlaying='y',
                side='right'
            ),
            showlegend=True,
            hovermode='x unified',
            height=300
        )
        
        return fig

    def _create_exploration_speed_chart(self) -> go.Figure:
        """Créer le graphique de vitesse d'exploration"""
        if len(self.metrics_history['timestamp']) < 2:
            return go.Figure()
        
        # Calculer la vitesse d'exploration (cellules/step)
        timestamps = self.metrics_history['timestamp']
        explored = self.metrics_history['explored_cells']
        
        speeds = []
        for i in range(1, len(explored)):
            time_diff = (timestamps[i] - timestamps[i-1]).total_seconds()
            if time_diff > 0:
                speed = (explored[i] - explored[i-1]) / time_diff
                speeds.append(speed)
            else:
                speeds.append(0)
        
        # Ajouter un point pour aligner avec les timestamps
        if speeds:
            speeds.insert(0, speeds[0])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=speeds if speeds else [0],
            mode='lines',
            name='Vitesse d\'Exploration',
            line=dict(color='#e74c3c', width=2),
            fill='tozeroy',
            hovertemplate='<b>Vitesse</b>: %{y:.2f} cellules/s<br>%{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Vitesse d\'Exploration',
            xaxis=dict(title='Temps'),
            yaxis=dict(title='Cellules/Secondes'),
            showlegend=True,
            hovermode='x unified',
            height=300
        )
        
        return fig

    def _create_coordination_metrics_chart(self) -> go.Figure:
        """Créer le graphique des métriques de coordination"""
        if not self.metrics_history['timestamp']:
            return go.Figure()
        
        fig = go.Figure()
        
        # Efficacité de coordination
        fig.add_trace(go.Scatter(
            x=self.metrics_history['timestamp'],
            y=self.metrics_history['efficiency'],
            mode='lines',
            name='Efficacité',
            line=dict(color='#9b59b6', width=3),
            hovertemplate='<b>Efficacité</b>: %{y:.3f}<br>%{x}<extra></extra>'
        ))
        
        # Collisions
        fig.add_trace(go.Scatter(
            x=self.metrics_history['timestamp'],
            y=self.metrics_history['collisions'],
            mode='lines',
            name='Collisions',
            line=dict(color='#e74c3c', width=2),
            hovertemplate='<b>Collisions</b>: %{y}<br>%{x}<extra></extra>'
        ))
        
        # Redondance
        fig.add_trace(go.Scatter(
            x=self.metrics_history['timestamp'],
            y=self.metrics_history['redundancy'],
            mode='lines',
            name='Redondance',
            line=dict(color='#f39c12', width=2),
            hovertemplate='<b>Redondance</b>: %{y}<br>%{x}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Métriques de Coordination',
            xaxis=dict(title='Temps'),
            yaxis=dict(title='Valeur'),
            showlegend=True,
            hovermode='x unified',
            height=300
        )
        
        return fig

    def _create_agent_distribution_chart(self) -> go.Figure:
        """Créer le graphique de distribution des agents"""
        agents_data = self._get_agents_data()
        
        if not agents_data:
            return go.Figure()
        
        agent_ids = list(agents_data.keys())
        efficiencies = [data['efficiency'] for data in agents_data.values()]
        rewards = [data['total_reward'] for data in agents_data.values()]
        cells_discovered = [data['cells_discovered'] for data in agents_data.values()]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=[f'Agent {aid}' for aid in agent_ids],
            y=efficiencies,
            name='Efficacité',
            marker_color='#3498db',
            hovertemplate='<b>%{x}</b><br>Efficacité: %{y:.2f}<extra></extra>'
        ))
        
        fig.add_trace(go.Bar(
            x=[f'Agent {aid}' for aid in agent_ids],
            y=cells_discovered,
            name='Cellules Découvertes',
            marker_color='#2ecc71',
            hovertemplate='<b>%{x}</b><br>Cellules: %{y}<extra></extra>',
            yaxis='y2'
        ))
        
        fig.update_layout(
            title='Distribution des Performances',
            xaxis=dict(title='Agents'),
            yaxis=dict(title='Efficacité'),
            yaxis2=dict(
                title='Cellules Découvertes',
                overlaying='y',
                side='right'
            ),
            barmode='group',
            showlegend=True,
            height=300
        )
        
        return fig

    def _create_agent_performance_chart(self) -> go.Figure:
        """Créer le graphique des performances des agents dans le temps"""
        if not any(self.agent_metrics_history.values()):
            return go.Figure()
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        for i, (agent_id, history) in enumerate(self.agent_metrics_history.items()):
            if history['timestamp'] and history['efficiency']:
                fig.add_trace(go.Scatter(
                    x=history['timestamp'],
                    y=history['efficiency'],
                    mode='lines',
                    name=f'Agent {agent_id}',
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f'<b>Agent {agent_id}</b><br>Efficacité: %{{y:.2f}}<br>%{{x}}<extra></extra>'
                ))
        
        fig.update_layout(
            title='Efficacité des Agents dans le Temps',
            xaxis=dict(title='Temps'),
            yaxis=dict(title='Efficacité'),
            showlegend=True,
            hovermode='x unified',
            height=300
        )
        
        return fig

    def _create_agent_rewards_chart(self) -> go.Figure:
        """Créer le graphique des récompenses des agents"""
        if not any(self.agent_metrics_history.values()):
            return go.Figure()
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        
        for i, (agent_id, history) in enumerate(self.agent_metrics_history.items()):
            if history['timestamp'] and history['reward']:
                fig.add_trace(go.Scatter(
                    x=history['timestamp'],
                    y=history['reward'],
                    mode='lines',
                    name=f'Agent {agent_id}',
                    line=dict(color=colors[i % len(colors)], width=2),
                    stackgroup='one',
                    hovertemplate=f'<b>Agent {agent_id}</b><br>Récompense: %{{y:.1f}}<br>%{{x}}<extra></extra>'
                ))
        
        fig.update_layout(
            title='Récompenses Cumulées des Agents',
            xaxis=dict(title='Temps'),
            yaxis=dict(title='Récompense Totale'),
            showlegend=True,
            hovermode='x unified',
            height=300
        )
        
        return fig

    def _create_3d_visualization(self, viz_options: List[str]) -> go.Figure:
        """Créer la visualisation 3D"""
        agent_positions = [agent.position for agent in self.coordinator.agents]
        agent_targets = self.coordinator.agent_targets
        frontier_cells = list(self.matrix_manager.find_frontier_cells())
        
        show_trajectories = 'trajectories' in viz_options
        show_targets = 'targets' in viz_options
        show_frontiers = 'frontiers' in viz_options
        show_zones = 'zones' in viz_options
        
        assigned_zones = self.coordinator.assigned_zones if show_zones else None
        
        fig = self.viewer.create_static_3d_plot(
            agent_positions=agent_positions,
            agent_targets=agent_targets,
            frontier_cells=frontier_cells,
            title="Visualisation 3D Temps-Réel",
            show_trajectories=show_trajectories,
            show_zones=show_zones,
            assigned_zones=assigned_zones
        )
        
        return fig

    def _create_agent_stats_list(self):
        """Créer la liste des statistiques des agents"""
        agents_data = self._get_agents_data()
        
        if not agents_data:
            return html.P("Aucune donnée d'agent disponible")
        
        stats_cards = []
        for agent_id, data in agents_data.items():
            card = dbc.Card([
                dbc.CardHeader(f"🤖 Agent {agent_id}"),
                dbc.CardBody([
                    html.P(f"🎯 Position: {self.matrix_manager.index_to_pos(data['position'])}"),
                    html.P(f"💰 Récompense: {data['total_reward']:.1f}"),
                    html.P(f"🧭 Cellules: {data['cells_discovered']}"),
                    html.P(f"⚡ Efficacité: {data['efficiency']:.2f}"),
                    html.P(f"🔍 Exploration: {data['exploration_rate']:.1%}"),
                    html.P(f"📊 Steps: {data['steps_taken']}")
                ])
            ], style={'marginBottom': '10px'})
            
            stats_cards.append(card)
        
        return html.Div(stats_cards)

    def _start_simulation(self):
        """Démarrer la simulation"""
        if not self.is_running:
            self.is_running = True
            self.viewer.start_realtime_updates(self.coordinator)
            print("🚀 Simulation démarrée")

    def _pause_simulation(self):
        """Mettre en pause la simulation"""
        if self.is_running:
            self.is_running = False
            self.viewer.stop_realtime_updates()
            print("⏸️ Simulation mise en pause")

    def _reset_simulation(self):
        """Réinitialiser la simulation"""
        self._pause_simulation()
        
        # Réinitialiser les données
        for key in self.metrics_history:
            self.metrics_history[key] = []
        
        self.agent_metrics_history = {}
        for agent in self.coordinator.agents:
            self.agent_metrics_history[agent.agent_id] = {
                'timestamp': [], 'reward': [], 'cells_discovered': [],
                'efficiency': [], 'exploration_rate': []
            }
        
        # Réinitialiser la matrice et les agents
        self.matrix_manager.reset_exploration()
        self.coordinator._initialize_system()
        
        print("🔄 Simulation réinitialisée")

    def _update_configuration(self, coordination_strategy: str, agents_count: int, vision_range: int):
        """Mettre à jour la configuration"""
        # Mettre à jour la stratégie de coordination
        if hasattr(self.coordinator, 'coordination_strategy'):
            self.coordinator.coordination_strategy = coordination_strategy
        
        # Mettre à jour la portée de vision des agents
        for agent in self.coordinator.agents:
            if hasattr(agent, 'vision_range'):
                agent.vision_range = vision_range

    def run(self, host: str = '0.0.0.0', port: int = 8050, debug: bool = True):
        """
        Lancer le dashboard
        
        Args:
            host: Hôte pour le serveur
            port: Port pour le serveur
            debug: Mode debug
        """
        print(f"🌐 Dashboard accessible sur: http://{host}:{port}")
        self.app.run_server(host=host, port=port, debug=debug)

    def __del__(self):
        """Destructeur - nettoyer les ressources"""
        self._pause_simulation()


# Fonction utilitaire pour créer un dashboard de démonstration
def create_demo_dashboard():
    """Créer un dashboard de démonstration"""
    from src.core.matrix_3d_manager import Matrix3DManager
    from src.core.multi_robot_coordinator import MultiRobotCoordinator
    
    print("🎮 Création du dashboard de démonstration...")
    
    # Créer un environnement de test
    matrix = Matrix3DManager(8, 8, 3, obstacle_density=0.15)
    
    # Créer un coordinateur avec 3 agents
    coordinator = MultiRobotCoordinator(matrix, num_agents=3)
    
    # Créer le dashboard
    dashboard = MetricsDashboard(matrix, coordinator)
    
    print("✅ Dashboard de démonstration créé avec succès!")
    return dashboard

if __name__ == "__main__":
    # Créer et lancer le dashboard de démonstration
    demo_dashboard = create_demo_dashboard()
    demo_dashboard.run(debug=True)