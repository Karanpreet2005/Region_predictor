"""
Use LLM (OpenAI GPT) to predict geographical origins from names.
"""
import os
from openai import OpenAI
import pandas as pd
import json


class LLMPredictor:
    """
    Predict geographical regions using LLM.
    """
    
    def __init__(self, names_list, api_key=None):
        """
        Initialize with list of names.
        
        Args:
            names_list (list): List of last names
            api_key (str): OpenAI API key (optional, reads from env if None)
        """
        self.names_list = names_list
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        self.results = []
        
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
    
    def predict_origins(self):
        """
        Predict origins using LLM.
        
        Returns:
            pd.DataFrame: DataFrame with predictions
        """
        if not self.client:
            print("⚠️  No OpenAI API key found. Using fallback pattern matching...")
            return self._fallback_prediction()
        
        print(f"🤖 Analyzing {len(self.names_list)} names using GPT-4...")
        
        # Process names in batches to handle API limits
        batch_size = 20
        for i in range(0, len(self.names_list), batch_size):
            batch = self.names_list[i:i+batch_size]
            self._process_batch(batch)
        
        return self._create_dataframe()
    
    def _process_batch(self, names_batch):
        """Process a batch of names with LLM."""
        
        prompt = f"""Analyze these surnames and predict their most likely geographical origin region. For each surname, provide:
1. The most likely region (choose from: East Asia, Southeast Asia, South Asia, Middle East, Europe/North America, Eastern Europe, Latin America, Sub-Saharan Africa, Oceania)
2. Confidence score (0.0 to 1.0)
3. Brief reasoning

Surnames: {', '.join(names_batch)}

Respond in JSON format:
{{
  "predictions": [
    {{"name": "surname", "region": "region name", "confidence": 0.95, "reasoning": "brief explanation"}},
    ...
  ]
}}"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # Using mini for cost efficiency
                messages=[
                    {"role": "system", "content": "You are an expert in onomastics (the study of names) and cultural anthropology. Analyze surnames to determine their geographical and cultural origins with high accuracy."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # Lower temperature for more consistent results
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            
            if 'predictions' in result:
                for pred in result['predictions']:
                    self.results.append({
                        'last_name': pred.get('name', ''),
                        'detailed_region': pred.get('region', 'Europe/North America'),
                        'confidence': pred.get('confidence', 0.8),
                        'reasoning': pred.get('reasoning', '')
                    })
            
        except Exception as e:
            print(f"⚠️  LLM API error: {e}")
            print("   Falling back to pattern matching for this batch...")
            # Fallback for this batch
            for name in names_batch:
                from predict_regions import RegionPredictor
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
                    'confidence': pred_with_regions.iloc[0]['confidence'],
                    'reasoning': 'Pattern matching fallback'
                })
    
    def _fallback_prediction(self):
        """Fallback to pattern matching if LLM fails."""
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


def predict_with_llm(names_list, api_key=None):
    """
    Convenience function to predict origins using LLM.
    
    Args:
        names_list (list): List of last names
        api_key (str): Optional API key
        
    Returns:
        pd.DataFrame: Predictions
    """
    predictor = LLMPredictor(names_list, api_key)
    return predictor.predict_origins()
