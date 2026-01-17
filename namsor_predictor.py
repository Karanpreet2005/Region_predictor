"""
Use NamSor API to predict geographical origins from names.
"""
import requests
import pandas as pd
import time


class NamSorPredictor:
    """
    Predict geographical regions using NamSor API.
    """
    
    API_URL = "https://v2.namsor.com/NamSorAPIv2/api2/json/originBatch"
    
    # Mapping of NamSor regions to our simplified regions
    REGION_MAPPING = {
        # Asian regions
        'Eastern Asia': 'East Asia',
        'South-Eastern Asia': 'Southeast Asia',
        'Southern Asia': 'South Asia',
        'Central Asia': 'Central Asia',
        'Western Asia': 'Middle East',
        
        # Middle East & North Africa
        'Northern Africa': 'Middle East',
        
        # Europe
        'Eastern Europe': 'Eastern Europe',
        'Northern Europe': 'Europe/North America',
        'Southern Europe': 'Europe/North America',
        'Western Europe': 'Europe/North America',
        
        # Americas
        'Northern America': 'Europe/North America',
        'Latin America and the Caribbean': 'Latin America',
        'South America': 'Latin America',
        'Central America': 'Latin America',
        'Caribbean': 'Latin America',
        
        # Africa
        'Sub-Saharan Africa': 'Sub-Saharan Africa',
        'Eastern Africa': 'Sub-Saharan Africa',
        'Western Africa': 'Sub-Saharan Africa',
        'Middle Africa': 'Sub-Saharan Africa',
        'Southern Africa': 'Sub-Saharan Africa',
        
        # Oceania
        'Australia and New Zealand': 'Oceania',
        'Melanesia': 'Oceania',
        'Micronesia': 'Oceania',
        'Polynesia': 'Oceania',
    }
    
    def __init__(self, names_list, api_key=None):
        """
        Initialize with list of names.
        
        Args:
            names_list (list): List of last names
            api_key (str): NamSor API key (optional, uses free tier if None)
        """
        self.names_list = names_list
        self.api_key = api_key
        self.results = []
    
    def predict_origins(self):
        """
        Predict origins using NamSor API.
        
        Returns:
            pd.DataFrame: DataFrame with predictions
        """
        print(f"Calling NamSor API for {len(self.names_list)} names...")
        
        # Prepare batch request
        batch_data = {
            "personalNames": [
                {
                    "id": str(i),
                    "firstName": "Unknown",
                    "lastName": name
                }
                for i, name in enumerate(self.names_list)
            ]
        }
        
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        
        if self.api_key:
            headers["X-API-KEY"] = self.api_key
        
        try:
            response = requests.post(
                self.API_URL,
                json=batch_data,
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                self._parse_response(data)
            elif response.status_code == 401:
                print("⚠️  API key required. Using fallback pattern matching...")
                return self._fallback_prediction()
            elif response.status_code == 403:
                print("⚠️  API quota exceeded. Using fallback pattern matching...")
                return self._fallback_prediction()
            else:
                print(f"⚠️  API error {response.status_code}. Using fallback pattern matching...")
                return self._fallback_prediction()
                
        except Exception as e:
            print(f"⚠️  API call failed: {e}. Using fallback pattern matching...")
            return self._fallback_prediction()
        
        return self._create_dataframe()
    
    def _parse_response(self, data):
        """Parse NamSor API response."""
        if 'personalNames' in data:
            for item in data['personalNames']:
                name = item.get('lastName', '')
                region_raw = item.get('region', 'Unknown')
                country = item.get('countryOrigin', 'Unknown')
                probability = item.get('probabilityCalibrated', 0.5)
                
                # Map to our simplified regions
                region = self.REGION_MAPPING.get(region_raw, 'Europe/North America')
                
                self.results.append({
                    'last_name': name,
                    'region_raw': region_raw,
                    'detailed_region': region,
                    'country': country,
                    'confidence': probability
                })
    
    def _fallback_prediction(self):
        """Fallback to pattern matching if API fails."""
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


def predict_with_namsor(names_list, api_key=None):
    """
    Convenience function to predict origins using NamSor.
    
    Args:
        names_list (list): List of last names
        api_key (str): Optional API key
        
    Returns:
        pd.DataFrame: Predictions
    """
    predictor = NamSorPredictor(names_list, api_key)
    return predictor.predict_origins()
