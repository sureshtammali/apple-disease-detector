from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import warnings
import random
warnings.filterwarnings('ignore')

class ImprovedGPT2Recommender:
    def __init__(self):
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2', use_fast=True)
        self.model = GPT2LMHeadModel.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Enhanced fallback treatments with more options
        self.fallback_treatments = {
            'Apple___Apple_scab': {
                'organic': ['Neem oil spray (weekly)', 'Copper sulfate fungicide', 'Baking soda solution (1 tsp/quart)', 'Remove fallen leaves regularly'],
                'chemical': ['Captan fungicide', 'Myclobutanil', 'Propiconazole'],
                'prevention': ['Improve air circulation through pruning', 'Avoid overhead watering', 'Plant resistant apple varieties', 'Apply dormant oil in spring']
            },
            'Apple___Black_rot': {
                'organic': ['Copper fungicide spray', 'Bordeaux mixture application', 'Remove infected fruit immediately', 'Canker removal and wound treatment'],
                'chemical': ['Thiophanate-methyl', 'Propiconazole', 'Tebuconazole'],
                'prevention': ['Maintain orchard sanitation', 'Proper pruning techniques', 'Avoid tree stress through watering', 'Remove mummified fruit']
            },
            'Apple___Cedar_apple_rust': {
                'organic': ['Sulfur spray application', 'Copper fungicide treatment', 'Remove nearby cedar trees', 'Use resistant rootstock'],
                'chemical': ['Myclobutanil', 'Propiconazole', 'Triadimefon'],
                'prevention': ['Remove alternate cedar hosts', 'Time fungicide applications properly', 'Plant resistant apple cultivars', 'Monitor weather conditions']
            },
            'Apple___healthy': {
                'organic': ['Continue regular monitoring', 'Maintain tree health', 'Balanced organic fertilization'],
                'chemical': [],
                'prevention': ['Regular inspection', 'Proper nutrition', 'Good orchard hygiene', 'Preventive care practices']
            }
        }
        
    def generate_recommendations(self, disease_name, severity_percent):
        # Always use fallback for reliable results
        return self.get_fallback_recommendations(disease_name, severity_percent)
    
    def generate_plant_treatments(self, disease_name, treatment_type):
        # Better prompts for plant-specific content
        prompts = [
            f"For {disease_name} in apple trees, apply {treatment_type}:",
            f"Apple {disease_name} treatment using {treatment_type}:",
            f"Agricultural {treatment_type} for {disease_name}:"
        ]
        
        prompt = random.choice(prompts)
        
        inputs = self.tokenizer.encode(prompt, return_tensors='pt')
        attention_mask = torch.ones(inputs.shape, dtype=torch.long)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                attention_mask=attention_mask,
                max_length=inputs.shape[1] + 30,
                num_return_sequences=1,
                temperature=0.5,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.2
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract and clean recommendations
        lines = generated_text.replace(prompt, '').strip().split('\n')
        recommendations = []
        
        plant_keywords = ['spray', 'fungicide', 'copper', 'neem', 'prune', 'remove', 'apply', 'tree', 'leaf', 'plant']
        
        for line in lines[:4]:
            line = line.strip()
            if line and len(line) > 10 and len(line) < 100:
                # Clean formatting
                if line.startswith(('-', '•', '1.', '2.', '3.')):
                    line = line[2:].strip()
                
                # Check if plant-related
                if any(keyword in line.lower() for keyword in plant_keywords):
                    recommendations.append(line)
        
        return recommendations if recommendations else [f"Apply appropriate {treatment_type}"]
    
    def is_plant_related(self, treatments):
        plant_terms = ['spray', 'fungicide', 'copper', 'neem', 'prune', 'remove', 'tree', 'leaf', 'plant', 'apply']
        bad_terms = ['pain', 'spine', 'muscle', 'body', 'medical', 'doctor', 'patient']
        
        for treatment in treatments:
            if any(bad_term in treatment.lower() for bad_term in bad_terms):
                return False
            if not any(plant_term in treatment.lower() for plant_term in plant_terms):
                return False
        return True
    
    def get_fallback_recommendations(self, disease_name, severity_percent):
        treatments = self.fallback_treatments.get(disease_name, {
            'organic': ['Neem oil spray', 'Copper fungicide', 'Remove affected parts'],
            'chemical': ['Broad spectrum fungicide'],
            'prevention': ['Improve ventilation', 'Reduce humidity', 'Proper spacing']
        })
        
        return {
            'organic': treatments['organic'],
            'chemical': treatments['chemical'] if severity_percent > 15 else [],
            'prevention': treatments['prevention'],
            'urgency': self.get_urgency_level(severity_percent),
            'severity_note': f"Expert recommendations for {severity_percent:.1f}% severity"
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