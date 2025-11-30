Graph Coloring Genetic Algorithm Project
BLM22332E/BLM20364E Heuristic Optimization Algorithms
Final Exam Term Project
📋 Project Overview
This project contains an advanced Genetic Algorithm implementation to solve the Graph Coloring Problem. The graph coloring problem aims to color the nodes of a graph using the minimum number of colors such that no adjacent nodes have the same color.
🎯 Problem Definition
Graph Coloring Problem: For a given graph G=(V,E), color all nodes such that adjacent nodes have different colors and minimize the number of colors used.

Input: Graph G=(V,E)
Output: Color assignment for each node
Objective: Minimum number of colors (chromatic number)
Constraint: Adjacent nodes must have different colors

🏗️ Project Structure
HEURISTIC_PROJECT/
├── src/                          # Main source codes
│   ├── core/                     # Core algorithms
│   │   ├── graph_coloring_ga.py  # Main GA class
│   │   ├── genetic_operators.py  # GA operators
│   │   └── graph_loader.py       # Graph loading
│   ├── optimization/             # Optimization tools
│   │   └── parameter_tuning.py   # Parameter optimization
│   ├── visualization/            # Visualization
│   │   └── graph_visualizer.py   # Graph visualization
│   ├── tests/                    # Test files
│   ├── config.py                 # Configurations
│   ├── utils.py                  # Utility functions
│   └── main.py                   # Main runner
├── data/                         # Data files
│   ├── graphs/                   # Graph files
│   └── benchmark/                # Benchmark data
├── results/                      # Output files
│   ├── plots/                    # Charts
│   ├── reports/                  # HTML reports
│   └── csv/                      # CSV results
├── docs/                         # Documentation
├── requirements.txt              # Python requirements
└── README.md                     # This file
🚀 Installation and Execution
Requirements
bashpip install -r requirements.txt
Required packages:

numpy>=1.21.0
matplotlib>=3.5.0
networkx>=2.8.0
pandas>=1.3.0
seaborn>=0.11.0
plotly>=5.0.0
scikit-optimize>=0.9.0

Quick Start
bash# Run main program
python src/main.py

# Or direct test
python src/tests/test_ga.py
🧬 Algorithm Features
Basic GA Components
Chromosome Representation: Color index for each node [0, 1, 2, ...]
Fitness Function: fitness = -conflicts - 0.1 * colors_used
Selection Operators:

Tournament Selection
Roulette Wheel Selection

Crossover Operators:

Uniform Crossover
Single Point Crossover
Order Crossover

Mutation Operators:

Random Mutation
Smart Mutation (targets conflicting nodes)
Guided Mutation (fitness gradient tracking)

Advanced Features
✅ Adaptive Parameter Control: Automatically adjust parameters as generations progress
✅ Elitism: Preserve best individuals
✅ Smart Initialization: 30% greedy, 70% random
✅ Diversity Monitoring: Track population diversity
✅ Parameter Optimization: Grid search and Bayesian optimization
✅ Visualization Tools: Interactive charts and dashboards
📊 Configurations
Ready-made Algorithms
ConfigurationPopulationGenerationsFeaturesbasic50300Basic GA, fixed parametersadvanced100500Smart mutation, adaptive parametersintensive150800Guided mutation, high elitismtest30100For quick testing
Parameter Examples
python# Basic configuration
basic_config = {
    'population_size': 50,
    'max_generations': 300,
    'crossover_rate': 0.8,
    'mutation_rate': 0.1,
    'selection_type': 'tournament',
    'mutation_type': 'random'
}

# Advanced configuration
advanced_config = {
    'population_size': 100,
    'max_generations': 500,
    'crossover_rate': 0.9,
    'mutation_rate': 0.05,
    'selection_type': 'tournament',
    'mutation_type': 'smart',
    'adaptive_parameters': True
}
🎮 Usage Examples
1. Simple Graph Coloring
pythonfrom src.core.graph_loader import GraphLoader
from src.core.graph_coloring_ga import GraphColoringGA

# Load graph
loader = GraphLoader()
graph = loader.load_dimacs_format("data/graphs/gc_100_9")

# Run GA
ga = GraphColoringGA(graph, population_size=100, max_generations=500)
results = ga.run()

print(f"Colors used: {results['colors_used']}")
print(f"Valid coloring: {results['is_valid_coloring']}")
2. Parameter Optimization
pythonfrom src.optimization.parameter_tuning import ParameterTuner

tuner = ParameterTuner(graph, "test_graph")

param_grid = {
    'population_size': [50, 100, 150],
    'mutation_rate': [0.05, 0.1, 0.15]
}

results = tuner.grid_search(param_grid)
print(f"Best parameters: {tuner.best_params}")
3. Visualization
pythonfrom src.visualization.graph_visualizer import GraphVisualizer

visualizer = GraphVisualizer(graph, results['best_solution'])
visualizer.plot_graph_coloring(title="Graph Coloring Result")
visualizer.plot_interactive_graph()
📈 Performance Analysis
Evaluation Metrics

Number of Colors: Total number of colors used (should be minimized)
Validity: Whether the solution is valid
Number of Conflicts: Pairs of adjacent nodes with same color
Runtime: Total algorithm execution time
Convergence Speed: Rate of fitness function improvement

Benchmark Results
GraphNodesTargetBasic GAAdvanced GAIntensive GAgc_50_950911-129-109gc_100_9100912-1510-119-10gc_250_9250915-1812-1410-12gc_500_9500918-2214-1612-14
Quality Criteria
🏆 Excellent: Target ± 1 color
👍 Good: Target + 2-3 colors
👌 Acceptable: Target + 4-5 colors
⚠️ Needs Improvement: Target + 6+ colors
🧪 Test Modules
Unit Tests
bashpython src/tests/test_ga.py          # GA tests
python src/tests/test_operators.py   # Operator tests
python src/tests/test_loader.py      # Graph loader tests
Integration Tests
bashpython src/main.py                   # From main menu "7. Test Modules"
Test categories:
✅ Unit Tests: Basic functionality
✅ Performance Tests: Speed and efficiency
✅ Stress Tests: Large datasets
✅ Edge Case Tests: Boundary conditions
📊 Outputs and Reports
Auto-generated Files
Visual Outputs:

graph_coloring_*.png - Graph coloring visualization
interactive_graph_*.html - Interactive graph
parameter_analysis_*.png - Parameter analysis charts

Report Files:

performance_report_*.html - Detailed HTML report
results_*.csv - Results in CSV format
dashboard_*.html - Interactive dashboard

Data Files:

experiment_*.json - Experiment results
parameter_tuning_*.json - Parameter optimization
comparison_*.csv - Comparison data

🎯 Project Requirements Compliance
✅ Problem Formulation (15%)

Graph coloring problem definition
Appropriate chromosome representation
Effective fitness function

✅ GA Implementation (35%)

Complete GA implementation
Multiple selection/crossover/mutation operators
Elitism and replacement strategy

✅ Performance Analysis (15%)

Convergence analysis
Parameter sensitivity analysis
Benchmark comparisons

✅ Advanced Features (20%)

Parameter Tuning: Grid search & Bayesian optimization
Enhanced Operators: Smart/guided mutation
Visualization Tools: Interactive charts
Adaptive Control: Dynamic parameter adjustment

✅ Report and Presentation (15%)

Automatic HTML report generation
Comprehensive visualizations
CSV data export

🚨 Troubleshooting
Common Errors
Graph file not found:
bash# Check graph files
ls data/graphs/
Missing package:
bashpip install -r requirements.txt
Memory error:

Reduce population size
Use smaller graph

Performance Tips

Small graphs (< 50 nodes): population_size=50-100
Medium graphs (50-100 nodes): population_size=100-150
Large graphs (> 100 nodes): population_size=150-200

📚 Algorithm References
Basic Sources

Goldberg, D.E. (1989). Genetic Algorithms in Search, Optimization, and Machine Learning
Eiben, A.E. & Smith, J.E. (2015). Introduction to Evolutionary Computing
DIMACS Graph Coloring Challenge

Related Papers

Fleurent, C. & Ferland, J.A. (1996). Genetic and hybrid algorithms for graph coloring
Galinier, P. & Hao, J.K. (1999). Hybrid evolutionary algorithms for graph coloring
Malaguti, E. & Toth, P. (2010). A survey on vertex coloring problems

👥 Project Team

Developer: Habibe Sarıkaya- Fatma Zehra Tonga - Fatmanur Çalışkan
Course: BLM22332E/BLM20364E Heuristic Optimization Algorithms
Instructor: Cumali Türkmenoğlu
Term: Final Term Project

📄 License
This project was developed for educational purposes.
🎉 Conclusion
This project provides a comprehensive and effective genetic algorithm solution for the graph coloring problem. With advanced features, automatic parameter optimization, and detailed visualizations, it offers an academic-standard implementation.
🎯 Target Results:

80%+ success rate on DIMACS benchmarks
Results close to target color count
Solutions in reasonable time (< 10 minutes)
Comprehensive analysis and reporting