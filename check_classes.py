from transformers import AutoModelForImageClassification

model = AutoModelForImageClassification.from_pretrained("mesabo/agri-plant-disease-resnet50")

print("This model can detect the following plant diseases:")
print("=" * 50)
for id, label in model.config.id2label.items():
    print(f"{id}: {label}")

print(f"\nTotal classes: {len(model.config.id2label)}")