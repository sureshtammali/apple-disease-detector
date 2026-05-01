import os
import json
from apple_disease_advanced_model import AdvancedAppleDiseaseModel

def predict_single_image():
    """Predict a single apple image"""
    # Initialize model
    model = AdvancedAppleDiseaseModel(
        model_path='best_fast_cpu_model.pth',
        data_dir='C:/Users/ASUS/Desktop/Disease/Dataset/Apple_Fruit_Diseases'
    )
    
    # Get image path from user
    image_path = input("Enter the path to your apple image: ").strip()
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    print("🔍 Analyzing image...")
    
    # Make prediction
    result = model.predict_with_confidence(image_path)
    
    if result:
        print("\n" + "="*60)
        print("🍎 APPLE DISEASE DETECTION RESULTS")
        print("="*60)
        
        # Basic prediction info
        pred = result['prediction']
        print(f"📊 Prediction: {pred['class']}")
        print(f"🎯 Confidence: {pred['confidence']:.2%}")
        
        # Disease information
        disease_info = result['disease_info']
        if disease_info:
            print(f"\n🔬 Disease Information:")
            print(f"   Severity: {disease_info.get('severity', 'Unknown')}")
            print(f"   Symptoms: {disease_info.get('symptoms', 'N/A')}")
            print(f"   Economic Impact: {disease_info.get('economic_impact', 'Unknown')}")
        
        # Image quality
        img_quality = result['image_analysis']
        print(f"\n📸 Image Quality: {img_quality['quality_rating']} ({img_quality['quality_score']}/100)")
        print(f"   Resolution: {img_quality['resolution']}")
        print(f"   Brightness: {img_quality['brightness']:.1f}")
        print(f"   Contrast: {img_quality['contrast']:.1f}")
        
        # Risk assessment
        risk = result['risk_assessment']
        print(f"\n⚠️ Risk Assessment:")
        print(f"   Risk Level: {risk['level']}")
        print(f"   Action Urgency: {risk['action_urgency']}")
        print(f"   Economic Impact: {risk['economic_impact']}")
        
        # Recommendations
        print(f"\n💡 Recommendations:")
        for i, rec in enumerate(result['recommendation'], 1):
            print(f"   {i}. {rec}")
        
        # All probabilities
        print(f"\n📈 All Class Probabilities:")
        for class_name, prob in pred['all_probabilities'].items():
            print(f"   {class_name}: {prob:.2%}")
        
        print("="*60)
        
        # Save detailed result
        output_file = f"prediction_result_{os.path.basename(image_path)}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"💾 Detailed results saved to: {output_file}")
    
    else:
        print("❌ Failed to make prediction. Check if model file exists.")

def predict_batch_images():
    """Predict multiple images in a folder"""
    # Initialize model
    model = AdvancedAppleDiseaseModel(
        model_path='best_fast_cpu_model.pth',
        data_dir='C:/Users/ASUS/Desktop/Disease/Dataset/Apple_Fruit_Diseases'
    )
    
    # Get folder path from user
    folder_path = input("Enter the path to folder containing apple images: ").strip()
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return
    
    print("🔍 Analyzing all images in folder...")
    
    # Make batch predictions
    results = model.batch_predict(folder_path)
    
    if results:
        print(f"\n✅ Analyzed {len(results)} images")
        
        # Generate and save report
        report = model.generate_report(results, 'batch_analysis_report.json')
        
        # Show summary
        summary = report['analysis_summary']
        print(f"\n📊 BATCH ANALYSIS SUMMARY")
        print(f"Total Images: {summary['total_images_analyzed']}")
        print(f"Average Confidence: {summary['average_confidence']:.2%}")
        
        print(f"\n🦠 Disease Distribution:")
        for disease, count in summary['disease_distribution'].items():
            percentage = (count / summary['total_images_analyzed']) * 100
            print(f"   {disease}: {count} ({percentage:.1f}%)")
        
        print(f"\n💡 Batch Recommendations:")
        for i, rec in enumerate(report['recommendations'], 1):
            print(f"   {i}. {rec}")
        
        # Create visualization
        try:
            model.visualize_predictions(results, 'batch_analysis_visualization.png')
        except Exception as e:
            print(f"⚠️ Could not create visualization: {e}")
    
    else:
        print("❌ No valid images found in the folder.")

def main():
    """Main menu for the inference script"""
    print("🍎 Advanced Apple Disease Detection System")
    print("=" * 50)
    print("1. Predict single image")
    print("2. Predict batch of images")
    print("3. Exit")
    
    while True:
        choice = input("\nSelect an option (1-3): ").strip()
        
        if choice == '1':
            predict_single_image()
        elif choice == '2':
            predict_batch_images()
        elif choice == '3':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please select 1, 2, or 3.")

if __name__ == "__main__":
    main()