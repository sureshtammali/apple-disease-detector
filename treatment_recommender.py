class TreatmentRecommender:
    def __init__(self):
        self.treatments = {
            'Apple___Apple_scab': {
                'organic': ['Neem oil spray', 'Copper fungicide', 'Remove infected leaves'],
                'chemical': ['Captan fungicide', 'Myclobutanil', 'Propiconazole'],
                'prevention': ['Improve air circulation', 'Avoid overhead watering', 'Plant resistant varieties']
            },
            'Tomato___Late_blight': {
                'organic': ['Copper sulfate', 'Bacillus subtilis', 'Remove infected plants'],
                'chemical': ['Chlorothalonil', 'Mancozeb', 'Metalaxyl'],
                'prevention': ['Drip irrigation', 'Mulching', 'Crop rotation']
            },
            'Corn_(maize)___Northern_Leaf_Blight': {
                'organic': ['Trichoderma', 'Compost tea', 'Resistant hybrids'],
                'chemical': ['Azoxystrobin', 'Propiconazole', 'Tebuconazole'],
                'prevention': ['Crop rotation', 'Residue management', 'Balanced fertilization']
            }
        }
    
    def get_recommendations(self, disease_name, severity_percent):
        # Dynamic disease-specific treatments
        disease_treatments = {
            'Apple___Apple_scab': {
                'organic': ['Neem oil spray (weekly)', 'Copper sulfate fungicide', 'Baking soda solution', 'Remove fallen leaves'],
                'chemical': ['Captan', 'Myclobutanil', 'Propiconazole'],
                'prevention': ['Prune for air circulation', 'Avoid overhead watering', 'Plant resistant varieties']
            },
            'Apple___Black_rot': {
                'organic': ['Copper fungicide', 'Bordeaux mixture', 'Remove infected fruit', 'Canker removal'],
                'chemical': ['Thiophanate-methyl', 'Propiconazole', 'Tebuconazole'],
                'prevention': ['Sanitation practices', 'Proper pruning', 'Avoid tree stress']
            },
            'Apple___Cedar_apple_rust': {
                'organic': ['Sulfur spray', 'Copper fungicide', 'Remove cedar trees nearby', 'Resistant rootstock'],
                'chemical': ['Myclobutanil', 'Propiconazole', 'Triadimefon'],
                'prevention': ['Remove alternate hosts', 'Fungicide timing', 'Resistant cultivars']
            }
        }
        
        # Get treatments or use generic
        treatments = disease_treatments.get(disease_name, {
            'organic': ['Neem oil', 'Copper fungicide', 'Remove affected parts'],
            'chemical': ['Broad spectrum fungicide'],
            'prevention': ['Improve ventilation', 'Reduce humidity', 'Proper spacing']
        })
        
        # Adjust chemical recommendations based on severity
        chemical_treatments = treatments['chemical'] if severity_percent > 15 else []
        
        # Add severity-based urgency
        urgency = self.get_urgency_level(severity_percent)
        
        return {
            'organic': treatments['organic'],
            'chemical': chemical_treatments,
            'prevention': treatments['prevention'],
            'urgency': urgency,
            'severity_note': f"Current severity: {severity_percent:.1f}%"
        }
    
    def get_generic_recommendations(self, severity_percent):
        return {
            'organic': ['Neem oil', 'Copper fungicide', 'Remove affected parts'],
            'chemical': ['Broad spectrum fungicide'] if severity_percent > 20 else [],
            'prevention': ['Improve ventilation', 'Reduce humidity', 'Proper spacing'],
            'urgency': self.get_urgency_level(severity_percent)
        }
    
    def get_urgency_level(self, severity_percent):
        if severity_percent < 10:
            return "Monitor closely"
        elif severity_percent < 30:
            return "Treat within 3-5 days"
        elif severity_percent < 50:
            return "Immediate treatment required"
        else:
            return "Emergency - treat immediately"