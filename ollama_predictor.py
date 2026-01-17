"""
Use local Ollama LLM to predict geographical origins from names.
Completely FREE - no API keys needed!
"""
import requests
import pandas as pd
import json


class OllamaPredictor:
    """
    Predict geographical regions using local Ollama LLM.
    """
    
    OLLAMA_URL = "http://localhost:11434/api/generate"
    
    def __init__(self, names_list):
        """
        Initialize with list of names.
        
        Args:
            names_list (list): List of last names
        """
        self.names_list = names_list
        self.results = []
    
    def predict_origins(self):
        """
        Predict origins using local Ollama LLM.
        
        Returns:
            pd.DataFrame: DataFrame with predictions
        """
        print(f"🤖 Analyzing {len(self.names_list)} names using local AI (Llama 3.2)...")
        
        # Check if Ollama is running
        try:
            requests.get("http://localhost:11434", timeout=2)
        except:
            print("⚠️  Ollama not running. Starting it...")
            print("   Run: brew services start ollama")
            return self._fallback_prediction()
        
        # Process names in batches
        batch_size = 15
        for i in range(0, len(self.names_list), batch_size):
            batch = self.names_list[i:i+batch_size]
            print(f"   Processing batch {i//batch_size + 1}/{(len(self.names_list)-1)//batch_size + 1}...")
            self._process_batch(batch)
        
        return self._create_dataframe()
    
    def _process_batch(self, names_batch):
        """Process a batch of names with Ollama."""
        
        prompt = f"""Analyze these surnames and predict their geographical origin. For each surname, respond with ONLY a JSON array in this exact format:

[
  {{"name": "surname", "region": "region_name", "confidence": 0.95}},
  ...
]

Available regions: East Asia, Southeast Asia, South Asia, Middle East, Europe/North America, Eastern Europe, Latin America, Sub-Saharan Africa

Surnames: {', '.join(names_batch)}

Respond with ONLY the JSON array, no other text."""

        try:
            response = requests.post(
                self.OLLAMA_URL,
                json={
                    "model": "llama3.2:3b",
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.3
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get('response', '').strip()
                
                # Extract JSON from response
                start_idx = response_text.find('[')
                end_idx = response_text.rfind(']') + 1
                
                if start_idx >= 0 and end_idx > start_idx:
                    json_str = response_text[start_idx:end_idx]
                    predictions = json.loads(json_str)
                    
                    for pred in predictions:
                        self.results.append({
                            'last_name': pred.get('name', ''),
                            'detailed_region': pred.get('region', 'Europe/North America'),
                            'confidence': pred.get('confidence', 0.7)
                        })
                else:
                    # Fallback for this batch
                    print(f"   Warning: Could not parse LLM response for batch, using pattern matching...")
                    self._fallback_batch(names_batch)
            else:
                print(f"   Error: Ollama API returned {response.status_code}")
                self._fallback_batch(names_batch)
                
        except Exception as e:
            print(f"   Error with LLM: {e}")
            self._fallback_batch(names_batch)
    
    def _fallback_batch(self, names_batch):
        """Fallback to pattern matching for a batch."""
        from predict_regions import RegionPredictor
        
        for name in names_batch:
            df_temp = pd.DataFrame({
                'last_name': [name],
                'first_name': ['Student'],
                'full_name': [f'Student {name}']
            })
            predictor = RegionPredictor(df_temp)
            pred = predictor.predict_from_surname()
            pred_with_regions = predictor.map_to_regions(pred)
            
            self.results.append({
                'last_name': name,
                'detailed_region': pred_with_regions.iloc[0]['detailed_region'],
                'confidence': pred_with_regions.iloc[0]['confidence']
            })
    
    def _fallback_prediction(self):
        """Fallback to pattern matching if Ollama fails."""
        from predict_regions import RegionPredictor
        
        df = pd.DataFrame({
            'last_name': self.names_list,
            'first_name': ['Student'] * len(self.names_list),
            'full_name': [f'Student {name}' for name in self.names_list]
        })
        
        predictor = RegionPredictor(df)
        predictions = predictor.predict_from_surname()
        predictions_with_regions = predictor.map_to_regions(predictions)
        
        return predictions_with_regions
    
    def _create_dataframe(self):
        """Create DataFrame from results."""
        if not self.results:
            return self._fallback_prediction()
        
        df = pd.DataFrame(self.results)
        df['first_name'] = 'Student'
        df['full_name'] = 'Student ' + df['last_name']
        
        return df


def predict_with_ollama(names_list):
    """
    Convenience function to predict origins using local Ollama LLM.
    
    Args:
        names_list (list): List of last names
        
    Returns:
        pd.DataFrame: Predictions
    """
    predictor = OllamaPredictor(names_list)
    return predictor.predict_origins()
