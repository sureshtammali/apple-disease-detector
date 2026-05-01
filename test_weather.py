from weather_analyzer import WeatherRiskAnalyzer

analyzer = WeatherRiskAnalyzer()
weather_data = analyzer.get_weather_data()

# Test with Apple Scab
risk_level, message = analyzer.analyze_disease_risk("Apple___Apple_scab", weather_data)
print(f"Disease: Apple Scab")
print(f"Risk Level: {risk_level}")
print(f"Message: {message}")
print(f"Weather: {weather_data['temperature']}°C, {weather_data['humidity']}% humidity")

# Test with unknown disease
risk_level2, message2 = analyzer.analyze_disease_risk("Unknown_Disease", weather_data)
print(f"\nUnknown Disease:")
print(f"Risk Level: {risk_level2}")
print(f"Message: {message2}")