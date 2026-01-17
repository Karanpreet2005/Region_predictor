# Region Predictor

A Python application that predicts geographical regions of origin from surnames using machine learning and AI models. The tool analyzes names and generates interactive world map visualizations showing the distribution of predicted origins.

## Features

- **Multiple Prediction Methods**:
  - Local AI using Ollama LLM
  - OpenAI GPT-4 API integration
  - Census-based ethnicity prediction
  - NamSor API integration for name origin analysis

- **Interactive Visualizations**:
  - World map with regional distribution
  - Color-coded countries based on prediction counts
  - Bubble charts showing regional concentrations
  - Hover details with individual names and confidence scores

- **Detailed Regional Classification**:
  - East Asia, Southeast Asia, South Asia
  - Latin America
  - Sub-Saharan Africa
  - Western Europe, Eastern Europe
  - Middle East
  - Other regions

## Project Structure

```
Region_predictor/
├── predict_regions.py      # Core prediction logic with surname analysis
├── llm_predictor.py         # OpenAI GPT-4 based predictions
├── ollama_predictor.py      # Local Ollama LLM predictions
├── namsor_predictor.py      # NamSor API integration
├── generate_map.py          # Command-line script to generate maps
├── visualize_map.py         # World map visualization module
├── requirements.txt         # Python dependencies
└── world_map.html          # Generated interactive map output
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Region_predictor
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install Ollama for local AI predictions:
```bash
# Visit https://ollama.ai for installation instructions
ollama pull llama3.2
```

## Usage

### Command Line

Generate a map from a list of names:

```bash
python generate_map.py "Smith, Patel, Rodriguez, Kim, Nguyen"
```

Or provide names via stdin:

```bash
echo -e "Smith\nPatel\nRodriguez" | python generate_map.py
```

### As a Python Module

```python
from ollama_predictor import predict_with_ollama
from visualize_map import WorldMapVisualizer

# List of surnames
names = ["Smith", "Patel", "Rodriguez", "Kim", "Nguyen"]

# Predict origins
predictions = predict_with_ollama(names)

# Generate visualization
visualizer = WorldMapVisualizer(predictions)
visualizer.create_world_map("output_map.html")
```

## Dependencies

- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **plotly** - Interactive visualizations
- **pycountry** - Country data
- **ethnicolr** - Census-based ethnicity prediction
- **kaleido** - Image export for plots
- **pytesseract** - OCR capabilities
- **Pillow** - Image processing
- **opencv-python** - Computer vision
- **openai** - OpenAI API (optional)

## How It Works

1. **Name Collection**: Input surnames are collected via command line or programmatically

2. **Prediction Engine**: Names are analyzed using:
   - Pattern matching against common surnames database
   - Machine learning models trained on census data
   - Large Language Models (local or cloud-based)
   - External APIs for enhanced accuracy

3. **Regional Mapping**: Predictions are mapped to specific geographical regions with confidence scores

4. **Visualization**: Results are rendered on an interactive world map using Plotly, showing:
   - Country-level distribution with color intensity
   - Regional bubbles with size proportional to name count
   - Individual name listings on hover

## Configuration

### API Keys (Optional)

For enhanced predictions, set environment variables:

```bash
export OPENAI_API_KEY="your-openai-key"
export NAMSOR_API_KEY="your-namsor-key"
```

### Prediction Methods

The tool automatically selects the best available method:
1. Ollama (local, privacy-focused, free)
2. OpenAI GPT-4 (cloud, requires API key)
3. Ethnicolr (fallback, pattern-based)

## Output

The application generates:
- **world_map.html**: Interactive HTML map that can be opened in any browser
- Console output with regional distribution statistics and confidence scores

## Example Output

```
📊 Regional Distribution:
----------------------------------------------------------------------
South Asia: 5 names (85.3% confidence)
East Asia: 3 names (92.1% confidence)
Latin America: 2 names (88.5% confidence)
Europe/North America: 1 name (75.0% confidence)
```

## Limitations

- Predictions are based on statistical patterns and may not always be accurate
- Some surnames are common across multiple regions
- Confidence scores indicate likelihood, not certainty
- Results should be interpreted with cultural sensitivity

## Contributing

Contributions are welcome! Areas for improvement:
- Additional surname databases
- More refined regional classifications
- Support for first names
- Historical surname tracking

## License

This project is available for educational and research purposes.

## Author

Karanpreet Dhaliwal

## Date

Created: January 2026
