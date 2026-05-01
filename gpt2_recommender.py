from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import warnings
warnings.filterwarnings('ignore')

class GPT2TreatmentRecommender:
    def __init__(self):
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2', use_fast=True)
        self.model = GPT2LMHeadModel.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def generate_recommendations(self, disease_name, severity_percent):
        # Create prompt for GPT-2
        disease_clean = disease_name.replace('Apple___', '').replace('_', ' ')
        
        prompt = f"Treatment for {disease_clean} with {severity_percent:.1f}% severity:\n\nOrganic treatments:"
        
        # Generate organic treatments
        organic = self.generate_text(prompt, max_length=50)
        
        # Generate chemical treatments if severe
        if severity_percent > 15:
            chemical_prompt = f"Chemical fungicides for {disease_clean}:"
            chemical = self.generate_text(chemical_prompt, max_length=30)
        else:
            chemical = []
        
        # Generate prevention
        prevention_prompt = f"Prevention methods for {disease_clean}:"
        prevention = self.generate_text(prevention_prompt, max_length=40)
        
        return {
            'organic': organic,
            'chemical': chemical,
            'prevention': prevention,
            'urgency': self.get_urgency_level(severity_percent),
            'severity_note': f"AI-generated for {severity_percent:.1f}% severity"
        }
    
    def generate_text(self, prompt, max_length=50):
        inputs = self.tokenizer.encode(prompt, return_tensors='pt')
        attention_mask = torch.ones(inputs.shape, dtype=torch.long)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs, 
                attention_mask=attention_mask,
                max_length=inputs.shape[1] + max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract recommendations from generated text
        lines = generated_text.replace(prompt, '').strip().split('\n')
        recommendations = []
        
        for line in lines[:3]:  # Take first 3 lines
            line = line.strip()
            if line and len(line) > 5:
                # Clean up the line
                if line.startswith('-') or line.startswith('•'):
                    line = line[1:].strip()
                recommendations.append(line)
        
        return recommendations if recommendations else ["Apply appropriate treatment"]
    
    def get_urgency_level(self, severity_percent):
        if severity_percent < 10:
            return "Monitor closely"
        elif severity_percent < 30:
            return "Treat within 3-5 days"
        elif severity_percent < 50:
            return "Immediate treatment required"
        else:
            return "Emergency - treat immediately"