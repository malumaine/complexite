import numpy as np
import random
from typing import List, Tuple, Dict, Set
import plotly.graph_objects as go
import json
import time

class Matrix3DManager:
    """
    Gestionnaire intelligent de matrice 3D
    Implémente la méthode de représentation matricielle étendue pour la 3D
    """
    
    def __init__(self, width: int, height: int, depth: int, obstacle_density: float = 0.2):
        """
        Initialise la matrice 3D
        
        Args:
            width: Largeur de la grille (axe X)
            height: Hauteur de la grille (axe Y) 
            depth: Profondeur/étages de la grille (axe Z)
            obstacle_density: Densité des obstacles (0.0 à 1.0)
        """
        self.width = width
        self.height = height
        self.depth = depth
        self.obstacle_density = obstacle_density
        
        # Calcul du nombre total de cellules
        self.total_cells = width * height * depth
        
        # Initialisation de la grille: 0=INCONNU, 1=LIBRE, 2=OBSTACLE
        self.grid = np.zeros(self.total_cells, dtype=int)
        
        # Historique des modifications
        self.modification_history = []
        self.creation_time = time.time()
        
        # Génération de l'environnement
        self.generate_obstacles()
        self.initialize_start_zone()
        
        print(f"✅ Matrice 3D créée: {width}x{height}x{depth} = {self.total_cells} cellules")
    
    def generate_obstacles(self):
        """
        Génération procédurale d'obstacles 3D réalistes
        Crée des structures connectées plutôt que du bruit aléatoire
        """
        print("🏗️  Génération des obstacles...")
        num_obstacles = int(self.total_cells * self.obstacle_density)
        
        obstacle_centers = []
        for _ in range(num_obstacles):
            # Choisir un point de départ aléatoire
            start_index = random.randint(0, self.total_cells - 1)
            x, y, z = self.index_to_pos(start_index)
            obstacle_centers.append((x, y, z))
            
            # Créer un petit amas d'obstacles autour du centre
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        new_x, new_y, new_z = x + dx, y + dy, z + dz
                        if self.is_valid_position(new_x, new_y, new_z):
                            new_index = self.pos_to_index(new_x, new_y, new_z)
                            # 70% de chance d'ajouter un obstacle dans l'amas
                            if random.random() < 0.7:
                                self.grid[new_index] = 2  # MARQUER COMME OBSTACLE
                                self.record_modification(new_index, 2, "obstacle_generation")
        
        print(f"🚧 {len(obstacle_centers)} amas d'obstacles générés")
    
    def initialize_start_zone(self):
        """
        Garantir que la zone de départ est libre et accessible
        """
        start_zone_indices = []
        
        # Créer une zone de départ 2x2 au premier étage
        for x in range(2):
            for y in range(2):
                for z in range(1):  # Seulement le premier étage
                    if self.is_valid_position(x, y, z):
                        index = self.pos_to_index(x, y, z)
                        if self.grid[index] == 2:  # Si c'est un obstacle, le supprimer
                            self.grid[index] = 1
                            self.record_modification(index, 1, "start_zone_clear")
                        elif self.grid[index] == 0:  # Si inconnu, marquer comme libre
                            self.grid[index] = 1
                            self.record_modification(index, 1, "start_zone_init")
                        start_zone_indices.append(index)
        
        print(f"📍 Zone de départ initialisée: {len(start_zone_indices)} cellules libres")
    
    def pos_to_index(self, x: int, y: int, z: int) -> int:
        """
        Convertir une position 3D en index unique dans la matrice
        
        Args:
            x: Coordonnée X (0 à width-1)
            y: Coordonnée Y (0 à height-1) 
            z: Coordonnée Z/étage (0 à depth-1)
            
        Returns:
            Index unique dans la matrice 1D
            
        Formule: z * (largeur * hauteur) + y * largeur + x
        """
        if not self.is_valid_position(x, y, z):
            raise ValueError(f"Position invalide: ({x}, {y}, {z})")
        
        return z * (self.width * self.height) + y * self.width + x
    
    def index_to_pos(self, index: int) -> Tuple[int, int, int]:
        """
        Convertir un index unique en position 3D
        
        Args:
            index: Index dans la matrice 1D (0 à total_cells-1)
            
        Returns:
            Tuple (x, y, z) représentant la position 3D
        """
        if index < 0 or index >= self.total_cells:
            raise ValueError(f"Index invalide: {index}")
        
        z = index // (self.width * self.height)
        remainder = index % (self.width * self.height)
        y = remainder // self.width
        x = remainder % self.width
        
        return (x, y, z)
    
    def is_valid_position(self, x: int, y: int, z: int) -> bool:
        """
        Vérifier si une position 3D est dans les limites de la grille
        
        Args:
            x: Coordonnée X
            y: Coordonnée Y
            z: Coordonnée Z/étage
            
        Returns:
            True si la position est valide, False sinon
        """
        return (0 <= x < self.width and 
                0 <= y < self.height and 
                0 <= z < self.depth)
    
    def is_valid_index(self, index: int) -> bool:
        """Vérifier si un index est valide"""
        return 0 <= index < self.total_cells
    
    def get_neighbors(self, index: int, connectivity: str = "6") -> List[int]:
        """
        Retourner tous les voisins accessibles depuis une position
        
        Args:
            index: Position de départ
            connectivity: Type de connectivité ("6" ou "26")
                          "6": seulement les directions cardinales (haut, bas, gauche, droite, avant, arrière)
                          "26": tous les voisins 3D (y compris diagonales)
        
        Returns:
            Liste des indices des cellules voisines valides
        """
        if not self.is_valid_index(index):
            return []
        
        x, y, z = self.index_to_pos(index)
        neighbors = []
        
        if connectivity == "6":
            # Connectivité 6: seulement les directions cardinales
            directions = [
                (-1, 0, 0), (1, 0, 0),    # gauche, droite
                (0, -1, 0), (0, 1, 0),    # devant, derrière
                (0, 0, -1), (0, 0, 1)     # bas, haut
            ]
        else:
            # Connectivité 26: tous les voisins 3D
            directions = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if dx == 0 and dy == 0 and dz == 0:
                            continue  # Exclure la position actuelle
                        directions.append((dx, dy, dz))
        
        for dx, dy, dz in directions:
            new_x, new_y, new_z = x + dx, y + dy, z + dz
            if self.is_valid_position(new_x, new_y, new_z):
                new_index = self.pos_to_index(new_x, new_y, new_z)
                neighbors.append(new_index)
        
        return neighbors
    
    def get_traversable_neighbors(self, index: int) -> List[int]:
        """
        Retourner seulement les voisins traversables (non obstacles)
        
        Args:
            index: Position de départ
            
        Returns:
            Liste des indices des voisins traversables
        """
        all_neighbors = self.get_neighbors(index, "6")  # Utiliser la connectivité 6 pour le mouvement
        traversable = []
        
        for neighbor in all_neighbors:
            if self.grid[neighbor] != 2:  # Exclure les obstacles
                traversable.append(neighbor)
        
        return traversable
    
    def get_visible_cells(self, position_index: int, vision_range: int = 1) -> List[int]:
        """
        Retourner toutes les cellules visibles depuis une position
        
        Args:
            position_index: Position de l'observateur
            vision_range: Portée de vision (en cellules)
            
        Returns:
            Liste des indices des cellules visibles
        """
        if not self.is_valid_index(position_index):
            return []
        
        visible_cells = [position_index]  # La cellule actuelle est toujours visible
        
        # Ajouter les cellules dans le rayon de vision
        for range_dist in range(1, vision_range + 1):
            neighbors_at_range = self.get_neighbors_in_range(position_index, range_dist)
            visible_cells.extend(neighbors_at_range)
        
        return list(set(visible_cells))  # Éliminer les doublons
    
    def get_neighbors_in_range(self, index: int, range_dist: int) -> List[int]:
        """Obtenir les voisins à une distance spécifique"""
        if range_dist == 0:
            return [index]
        
        x, y, z = self.index_to_pos(index)
        neighbors = []
        
        for dx in range(-range_dist, range_dist + 1):
            for dy in range(-range_dist, range_dist + 1):
                for dz in range(-range_dist, range_dist + 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    
                    new_x, new_y, new_z = x + dx, y + dy, z + dz
                    if self.is_valid_position(new_x, new_y, new_z):
                        distance = abs(dx) + abs(dy) + abs(dz)
                        if distance <= range_dist:
                            new_index = self.pos_to_index(new_x, new_y, new_z)
                            neighbors.append(new_index)
        
        return neighbors
    
    def get_cell_status(self, index: int) -> str:
        """
        Obtenir le statut textuel d'une cellule
        
        Args:
            index: Index de la cellule
            
        Returns:
            Statut: "INCONNU", "LIBRE", ou "OBSTACLE"
        """
        if not self.is_valid_index(index):
            return "INVALIDE"
        
        status_map = {0: "INCONNU", 1: "LIBRE", 2: "OBSTACLE"}
        return status_map.get(self.grid[index], "INVALIDE")
    
    def set_cell_status(self, index: int, status: int, reason: str = "manual"):
        """
        Modifier le statut d'une cellule
        
        Args:
            index: Index de la cellule
            status: Nouveau statut (0=INCONNU, 1=LIBRE, 2=OBSTACLE)
            reason: Raison de la modification (pour l'historique)
        """
        if not self.is_valid_index(index):
            raise ValueError(f"Index invalide: {index}")
        
        old_status = self.grid[index]
        self.grid[index] = status
        self.record_modification(index, status, reason, old_status)
    
    def record_modification(self, index: int, new_status: int, reason: str, old_status: int = None):
        """Enregistrer une modification dans l'historique"""
        if old_status is None:
            old_status = self.grid[index] if self.is_valid_index(index) else -1
        
        modification = {
            'timestamp': time.time(),
            'index': index,
            'position': self.index_to_pos(index),
            'old_status': old_status,
            'new_status': new_status,
            'reason': reason
        }
        self.modification_history.append(modification)
    
    def get_exploration_stats(self) -> Dict:
        """
        Calculer les statistiques complètes d'exploration
        
        Returns:
            Dictionnaire avec toutes les statistiques
        """
        total_unknown = np.sum(self.grid == 0)
        total_explored = np.sum(self.grid == 1)
        total_obstacles = np.sum(self.grid == 2)
        
        total_non_obstacle = total_explored + total_unknown
        coverage_rate = total_explored / total_non_obstacle if total_non_obstacle > 0 else 0
        
        # Statistiques par étage
        floor_stats = {}
        for z in range(self.depth):
            floor_indices = [self.pos_to_index(x, y, z) 
                           for x in range(self.width) 
                           for y in range(self.height)]
            floor_cells = self.grid[floor_indices]
            floor_stats[z] = {
                'explored': np.sum(floor_cells == 1),
                'obstacles': np.sum(floor_cells == 2),
                'unknown': np.sum(floor_cells == 0),
                'coverage': np.sum(floor_cells == 1) / (np.sum(floor_cells != 2)) if np.sum(floor_cells != 2) > 0 else 0
            }
        
        return {
            'total_cells': self.total_cells,
            'unknown': total_unknown,
            'explored': total_explored,
            'obstacles': total_obstacles,
            'coverage_rate': coverage_rate,
            'exploration_percentage': coverage_rate * 100,
            'obstacle_percentage': (total_obstacles / self.total_cells) * 100,
            'floor_stats': floor_stats,
            'matrix_dimensions': {
                'width': self.width,
                'height': self.height,
                'depth': self.depth
            }
        }
    
    def find_frontier_cells(self) -> Set[int]:
        """
        Trouver les cellules frontières entre exploré et inexploré
        
        Returns:
            Ensemble des indices des cellules frontières
        """
        frontier_cells = set()
        
        for index in range(self.total_cells):
            if self.grid[index] == 1:  # Si la cellule est explorée
                neighbors = self.get_neighbors(index, "6")
                for neighbor in neighbors:
                    if self.grid[neighbor] == 0:  # Si un voisin est inconnu
                        frontier_cells.add(neighbor)
        
        return frontier_cells
    
    def calculate_path_length(self, path: List[int]) -> float:
        """
        Calculer la longueur d'un chemin en 3D
        
        Args:
            path: Liste des indices formant le chemin
            
        Returns:
            Longueur totale du chemin (distance de Manhattan)
        """
        if len(path) < 2:
            return 0
        
        total_length = 0
        for i in range(len(path) - 1):
            pos1 = self.index_to_pos(path[i])
            pos2 = self.index_to_pos(path[i + 1])
            distance = abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1]) + abs(pos1[2] - pos2[2])
            total_length += distance
        
        return total_length
    
    def visualize_3d_grid(self, agent_positions: List[int] = None, 
                         title: str = "Exploration 3D", 
                         show_grid: bool = True) -> go.Figure:
        """
        Créer une visualisation interactive 3D de la grille
        
        Args:
            agent_positions: Liste des positions des agents
            title: Titre du graphique
            show_grid: Afficher la grille de référence
            
        Returns:
            Figure Plotly interactive
        """
        # Préparer les données
        explored_indices = np.where(self.grid == 1)[0]
        obstacle_indices = np.where(self.grid == 2)[0]
        unknown_indices = np.where(self.grid == 0)[0]
        
        fig = go.Figure()
        
        # Cellules explorées (vertes)
        if len(explored_indices) > 0:
            explored_points = [self.index_to_pos(i) for i in explored_indices]
            x_e, y_e, z_e = zip(*explored_points)
            fig.add_trace(go.Scatter3d(
                x=x_e, y=y_e, z=z_e,
                mode='markers',
                marker=dict(
                    size=4, 
                    color='lightgreen', 
                    opacity=0.7,
                    symbol='square'
                ),
                name='Zones Explorées',
                hovertemplate='<b>Exploré</b><br>Position: (%{x}, %{y}, %{z})<extra></extra>'
            ))
        
        # Obstacles (rouges)
        if len(obstacle_indices) > 0:
            obstacle_points = [self.index_to_pos(i) for i in obstacle_indices]
            x_o, y_o, z_o = zip(*obstacle_points)
            fig.add_trace(go.Scatter3d(
                x=x_o, y=y_o, z=z_o,
                mode='markers',
                marker=dict(
                    size=5, 
                    color='red', 
                    opacity=0.8,
                    symbol='square'
                ),
                name='Obstacles',
                hovertemplate='<b>Obstacle</b><br>Position: (%{x}, %{y}, %{z})<extra></extra>'
            ))
        
        # Zones inconnues (grises, optionnelles)
        if len(unknown_indices) > 0:
            unknown_points = [self.index_to_pos(i) for i in unknown_indices]
            x_u, y_u, z_u = zip(*unknown_points)
            fig.add_trace(go.Scatter3d(
                x=x_u, y=y_u, z=z_u,
                mode='markers',
                marker=dict(
                    size=3, 
                    color='lightgray', 
                    opacity=0.3,
                    symbol='square'
                ),
                name='Zones Inconnues',
                hovertemplate='<b>Inconnu</b><br>Position: (%{x}, %{y}, %{z})<extra></extra>'
            ))
        
        # Agents (bleus)
        if agent_positions:
            agent_points = [self.index_to_pos(i) for i in agent_positions]
            x_r, y_r, z_r = zip(*agent_points)
            fig.add_trace(go.Scatter3d(
                x=x_r, y=y_r, z=z_r,
                mode='markers',
                marker=dict(
                    size=10, 
                    color='blue', 
                    opacity=1.0,
                    symbol='circle',
                    line=dict(color='darkblue', width=2)
                ),
                name='Agents',
                hovertemplate='<b>Agent</b><br>Position: (%{x}, %{y}, %{z})<extra></extra>'
            ))
        
        # Grille de référence
        if show_grid:
            self._add_reference_grid(fig)
        
        # Configuration du layout
        fig.update_layout(
            title=dict(
                text=title,
                x=0.5,
                xanchor='center',
                font=dict(size=20)
            ),
            scene=dict(
                xaxis=dict(
                    title='X',
                    range=[0, self.width],
                    gridcolor='lightgray',
                    backgroundcolor='rgba(240, 240, 240, 0.1)'
                ),
                yaxis=dict(
                    title='Y', 
                    range=[0, self.height],
                    gridcolor='lightgray',
                    backgroundcolor='rgba(240, 240, 240, 0.1)'
                ),
                zaxis=dict(
                    title='Z (Étages)',
                    range=[0, self.depth],
                    gridcolor='lightgray',
                    backgroundcolor='rgba(240, 240, 240, 0.1)'
                ),
                aspectmode='cube',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            showlegend=True,
            height=800,
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        return fig
    
    def _add_reference_grid(self, fig: go.Figure):
        """Ajouter une grille de référence pour mieux visualiser l'espace 3D"""
        # Lignes selon X
        for y in range(self.height + 1):
            for z in range(self.depth + 1):
                fig.add_trace(go.Scatter3d(
                    x=[0, self.width], y=[y, y], z=[z, z],
                    mode='lines',
                    line=dict(color='gray', width=1, dash='dot'),
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        # Lignes selon Y
        for x in range(self.width + 1):
            for z in range(self.depth + 1):
                fig.add_trace(go.Scatter3d(
                    x=[x, x], y=[0, self.height], z=[z, z],
                    mode='lines',
                    line=dict(color='gray', width=1, dash='dot'),
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        # Lignes selon Z (étages)
        for x in range(self.width + 1):
            for y in range(self.height + 1):
                fig.add_trace(go.Scatter3d(
                    x=[x, x], y=[y, y], z=[0, self.depth],
                    mode='lines',
                    line=dict(color='gray', width=1, dash='dot'),
                    showlegend=False,
                    hoverinfo='skip'
                ))
    
    def export_to_json(self, filename: str = None):
        """
        Exporter la matrice complète en JSON
        
        Args:
            filename: Nom du fichier de sortie
        """
        if filename is None:
            filename = f"matrix_3d_{self.width}x{self.height}x{self.depth}_{int(time.time())}.json"
        
        export_data = {
            'metadata': {
                'width': self.width,
                'height': self.height,
                'depth': self.depth,
                'total_cells': self.total_cells,
                'obstacle_density': self.obstacle_density,
                'creation_time': self.creation_time,
                'export_time': time.time()
            },
            'grid': self.grid.tolist(),
            'stats': self.get_exploration_stats()
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"💾 Matrice exportée: {filename}")
        return filename
    
    def import_from_json(self, filename: str):
        """
        Importer une matrice depuis un fichier JSON
        
        Args:
            filename: Nom du fichier à importer
        """
        with open(filename, 'r') as f:
            import_data = json.load(f)
        
        metadata = import_data['metadata']
        self.width = metadata['width']
        self.height = metadata['height']
        self.depth = metadata['depth']
        self.total_cells = metadata['total_cells']
        self.obstacle_density = metadata['obstacle_density']
        
        self.grid = np.array(import_data['grid'], dtype=int)
        
        print(f"📁 Matrice importée: {filename}")
        print(f"📊 Statistiques: {import_data['stats']}")
    
    def reset_exploration(self):
        """Réinitialiser l'exploration (remettre toutes les cellules libres en inconnues)"""
        for index in range(self.total_cells):
            if self.grid[index] == 1:  # Si exploré
                self.grid[index] = 0  # Remettre en inconnu
                self.record_modification(index, 0, "reset_exploration")
        
        # Garder la zone de départ libre
        self.initialize_start_zone()
        print("🔄 Exploration réinitialisée")
    
    def __str__(self) -> str:
        """Représentation textuelle de la matrice"""
        stats = self.get_exploration_stats()
        return (f"Matrix3DManager({self.width}x{self.height}x{self.depth}) - "
                f"Exploré: {stats['explored']}/{stats['total_cells']} "
                f"({stats['exploration_percentage']:.1f}%)")
    
    def __repr__(self) -> str:
        return self.__str__()


# Fonctions utilitaires
def create_test_matrix():
    """Créer une matrice de test pour démonstration"""
    matrix = Matrix3DManager(6, 6, 3, obstacle_density=0.15)
    return matrix

def demo_visualization():
    """Démonstration de visualisation"""
    matrix = create_test_matrix()
    
    # Ajouter quelques positions d'agents simulées
    agent_positions = [
        matrix.pos_to_index(1, 1, 0),
        matrix.pos_to_index(3, 3, 1),
        matrix.pos_to_index(5, 5, 2)
    ]
    
    fig = matrix.visualize_3d_grid(agent_positions, "Démonstration Exploration 3D")
    fig.show()
    
    # Afficher les statistiques
    stats = matrix.get_exploration_stats()
    print("\n📊 STATISTIQUES DÉTAILLÉES:")
    for key, value in stats.items():
        if key != 'floor_stats':
            print(f"  {key}: {value}")
    
    print("\n🏠 STATISTIQUES PAR ÉTAGE:")
    for floor, floor_stat in stats['floor_stats'].items():
        print(f"  Étage {floor}: {floor_stat['explored']} exploré, "
              f"{floor_stat['obstacles']} obstacles, "
              f"{floor_stat['unknown']} inconnu")


if __name__ == "__main__":
    print("🧪 Test du Matrix3DManager...")
    
    # Test de base
    matrix = Matrix3DManager(5, 5, 2, obstacle_density=0.1)
    
    # Test des conversions
    test_pos = (2, 2, 1)
    test_index = matrix.pos_to_index(*test_pos)
    print(f"🔁 Test conversion: {test_pos} → index {test_index}")
    print(f"🔁 Test inversion: index {test_index} → {matrix.index_to_pos(test_index)}")
    
    # Test des voisins
    neighbors = matrix.get_neighbors(test_index)
    print(f"📍 Voisins de {test_index}: {len(neighbors)} voisins")
    
    # Test des statistiques
    stats = matrix.get_exploration_stats()
    print(f"📈 Couverture: {stats['coverage_rate']:.1%}")
    
    # Test frontières
    frontiers = matrix.find_frontier_cells()
    print(f"🎯 Cellules frontières: {len(frontiers)}")
    
    # Démonstration
    demo_visualization()