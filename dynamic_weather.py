import requests
import random
from datetime import datetime, timedelta

class DynamicWeatherAnalyzer:
    def __init__(self):
        self.api_key = "182470d97e0b732d13790085c950236e"  # Demo API
        self.base_url = "http://api.openweathermap.org/data/2.5"
    
    def get_real_weather_data(self, city="London"):
        try:
            # Real API call with demo key
            url = f"{self.base_url}/weather?q={city}&appid={self.api_key}&units=metric"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'temperature': round(data['main']['temp'], 1),
                    'humidity': data['main']['humidity'],
                    'rainfall': data.get('rain', {}).get('1h', 0) or 0,
                    'forecast': self.get_forecast_data(city),
                    'location': data['name'],
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M")
                }
            else:
                return self.generate_dynamic_weather()
        except:
            return self.generate_dynamic_weather()
    
    def generate_dynamic_weather(self):
        # Generate realistic weather variations
        base_temp = random.uniform(18, 28)
        base_humidity = random.uniform(60, 90)
        base_rain = random.uniform(0, 5)
        
        forecast = []
        for day in range(1, 6):
            temp_variation = random.uniform(-3, 3)
            humidity_variation = random.uniform(-10, 10)
            rain_variation = random.uniform(-1, 2)
            
            forecast.append({
                'day': day,
                'temp': max(15, min(35, base_temp + temp_variation)),
                'humidity': max(40, min(95, base_humidity + humidity_variation)),
                'rain': max(0, base_rain + rain_variation)
            })
        
        return {
            'temperature': round(base_temp, 1),
            'humidity': int(base_humidity),
            'rainfall': round(base_rain, 1),
            'forecast': forecast,
            'location': 'Demo Location',
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M")
        }
    
    def get_forecast_data(self, city):
        try:
            url = f"{self.base_url}/forecast?q={city}&appid={self.api_key}&units=metric"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                forecast = []
                for i in range(0, min(40, len(data['list'])), 8):
                    item = data['list'][i]
                    forecast.append({
                        'day': i//8 + 1,
                        'temp': round(item['main']['temp'], 1),
                        'humidity': item['main']['humidity'],
                        'rain': item.get('rain', {}).get('3h', 0) or 0
                    })
                return forecast[:5]
        except:
            pass
        
        return self.generate_forecast()
    
    def generate_forecast(self):
        base_temp = random.uniform(18, 28)
        forecast = []
        for day in range(1, 6):
            forecast.append({
                'day': day,
                'temp': round(base_temp + random.uniform(-3, 3), 1),
                'humidity': random.randint(60, 90),
                'rain': round(random.uniform(0, 5), 1)
            })
        return forecast
    
    def analyze_disease_risk(self, disease_name, weather_data):
        # Apple disease thresholds
        disease_factors = {
            'Apple___Apple_scab': {'humidity': 75, 'temp_range': (16, 24), 'rain': 2.0},
            'Apple___Black_rot': {'humidity': 70, 'temp_range': (20, 27), 'rain': 1.5},
            'Apple___Cedar_apple_rust': {'humidity': 80, 'temp_range': (18, 25), 'rain': 2.5},
        }
        
        # Handle healthy apples
        if 'healthy' in disease_name.lower():
            return "Low", "Healthy plants - maintain good growing conditions"
        
        # Get disease factors or default to Apple Scab
        factors = disease_factors.get(disease_name, disease_factors['Apple___Apple_scab'])
        
        risk_score = 0
        risk_details = []
        
        # Current conditions analysis
        if weather_data['humidity'] > factors['humidity']:
            risk_score += 30
            risk_details.append(f"High humidity ({weather_data['humidity']}%)")
        
        temp = weather_data['temperature']
        if factors['temp_range'][0] <= temp <= factors['temp_range'][1]:
            risk_score += 25
            risk_details.append(f"Optimal disease temperature ({temp}°C)")
        
        if weather_data['rainfall'] > factors['rain']:
            risk_score += 20
            risk_details.append(f"Excessive rainfall ({weather_data['rainfall']}mm)")
        
        # Forecast analysis
        forecast_days = 0
        for day in weather_data['forecast']:
            if (day['humidity'] > factors['humidity'] and 
                factors['temp_range'][0] <= day['temp'] <= factors['temp_range'][1] and
                day['rain'] > factors['rain']):
                forecast_days += 1
        
        if forecast_days >= 3:
            risk_score += 25
            risk_details.append(f"{forecast_days} days of favorable conditions ahead")
        
        # Determine risk level
        disease_name_clean = disease_name.replace('Apple___', '').replace('_', ' ')
        
        if risk_score >= 70:
            level = "High"
            message = f"Critical risk for {disease_name_clean}. Conditions: {', '.join(risk_details)}"
        elif risk_score >= 40:
            level = "Medium" 
            message = f"Moderate risk for {disease_name_clean}. Monitor: {', '.join(risk_details)}"
        else:
            level = "Low"
            message = f"Low risk for {disease_name_clean}. Current conditions not favorable"
        
        return level, message
    
    def get_prevention_advice(self, risk_level, disease_name, weather_data):
        base_advice = {
            "High": [
                "🚨 Apply preventive fungicide immediately",
                "🌬️ Improve air circulation around plants", 
                "💧 Switch to drip irrigation",
                "🔍 Inspect plants twice daily"
            ],
            "Medium": [
                "⚠️ Prepare fungicide for application",
                "🌿 Remove any infected plant material",
                "💨 Ensure adequate plant spacing",
                "👀 Monitor plants daily"
            ],
            "Low": [
                "✅ Continue routine monitoring",
                "🧹 Maintain good orchard hygiene",
                "💧 Water at soil level only",
                "🌱 Follow standard care practices"
            ]
        }
        
        advice = base_advice.get(risk_level, base_advice["Medium"])
        
        # Add weather-specific advice
        if weather_data['humidity'] > 80:
            advice.append("🌪️ Use fans to reduce humidity")
        if weather_data['rainfall'] > 3:
            advice.append("☔ Improve drainage systems")
        
        return advice