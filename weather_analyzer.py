import requests
from datetime import datetime, timedelta

class WeatherRiskAnalyzer:
    def __init__(self):
        # Free weather API (replace with your API key)
        self.api_key = "demo_key"  # Get from openweathermap.org
        self.base_url = "http://api.openweathermap.org/data/2.5"
    
    def get_weather_data(self, city="London"):
        # Mock data for demo (replace with real API call)
        return {
            'temperature': 22.5,
            'humidity': 78,
            'rainfall': 2.3,
            'forecast': [
                {'day': 1, 'temp': 23, 'humidity': 80, 'rain': 3.1},
                {'day': 2, 'temp': 21, 'humidity': 75, 'rain': 1.2},
                {'day': 3, 'temp': 24, 'humidity': 82, 'rain': 4.5},
                {'day': 4, 'temp': 20, 'humidity': 70, 'rain': 0.8},
                {'day': 5, 'temp': 25, 'humidity': 85, 'rain': 5.2}
            ]
        }
    
    def analyze_disease_risk(self, disease_name, weather_data):
        # Apple-specific disease risk factors
        apple_diseases = {
            'Apple___Apple_scab': {
                'humidity': 75, 'temp_range': (16, 24), 'rain': 2.5,
                'description': 'Apple Scab thrives in cool, wet conditions'
            },
            'Apple___Black_rot': {
                'humidity': 70, 'temp_range': (20, 27), 'rain': 1.5,
                'description': 'Black Rot develops in warm, humid weather'
            },
            'Apple___Cedar_apple_rust': {
                'humidity': 80, 'temp_range': (18, 25), 'rain': 3.0,
                'description': 'Cedar Apple Rust needs high moisture and moderate temps'
            },
            'Apple___healthy': {
                'humidity': 60, 'temp_range': (15, 30), 'rain': 1.0,
                'description': 'Healthy apple conditions'
            }
        }
        
        # Default to Apple Scab if not found
        disease_key = disease_name if disease_name in apple_diseases else 'Apple___Apple_scab'
        factors = apple_diseases[disease_key]
        
        risk_score = 0
        
        # Humidity risk
        if weather_data['humidity'] > factors['humidity']:
            risk_score += 35
        
        # Temperature risk
        temp = weather_data['temperature']
        if factors['temp_range'][0] <= temp <= factors['temp_range'][1]:
            risk_score += 30
        
        # Rainfall risk
        if weather_data['rainfall'] > factors['rain']:
            risk_score += 25
        
        # 5-day forecast risk
        forecast_risk = 0
        for day in weather_data['forecast'][:5]:
            if (day['humidity'] > factors['humidity'] and 
                factors['temp_range'][0] <= day['temp'] <= factors['temp_range'][1] and
                day['rain'] > factors['rain']):
                forecast_risk += 2
        
        risk_score += forecast_risk
        
        disease_display = disease_name.replace('Apple___', '').replace('_', ' ')
        
        if risk_score > 70:
            return "High", f"High risk of {disease_display} outbreak in next 5 days due to favorable conditions"
        elif risk_score > 40:
            return "Medium", f"Moderate risk for {disease_display} - monitor closely"
        else:
            return "Low", f"Low risk conditions for {disease_display}"
    
    def get_prevention_advice(self, risk_level, disease_name):
        if risk_level == "High":
            return [
                "🚨 Apply preventive fungicide immediately",
                "🌬️ Improve air circulation",
                "💧 Reduce irrigation frequency",
                "🔍 Monitor plants daily"
            ]
        elif risk_level == "Medium":
            return [
                "⚠️ Prepare fungicide for application",
                "🌿 Remove infected plant debris",
                "💨 Ensure good ventilation",
                "👀 Increase monitoring frequency"
            ]
        else:
            return [
                "✅ Continue regular monitoring",
                "🧹 Maintain field hygiene",
                "💧 Water at soil level",
                "🌱 Follow standard practices"
            ]