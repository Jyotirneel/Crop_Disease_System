"""
Agricultural Knowledge Base
Crop profiles, disease database, soil maps, label lists.
"""

CROP_DATABASE = {
    "Rice": {
        "scientific_name":       "Oryza sativa",
        "ideal_temperature_min": 20,
        "ideal_temperature_max": 35,
        "ideal_humidity_min":    60,
        "ideal_humidity_max":    80,
        "ideal_rainfall_mm":     1500,
        "ideal_soil":            ["Clay", "Loamy", "Silty"],
        "water_requirement":     "High (1200–2000 mm/season)",
        "growth_duration_days":  "90–150 days",
        "best_regions":          ["West Bengal", "Odisha", "Punjab", "Andhra Pradesh", "Tamil Nadu"],
        "description":           "Staple cereal crop grown in flooded paddies."
    },
    "Wheat": {
        "scientific_name":       "Triticum aestivum",
        "ideal_temperature_min": 10,
        "ideal_temperature_max": 25,
        "ideal_humidity_min":    40,
        "ideal_humidity_max":    60,
        "ideal_rainfall_mm":     600,
        "ideal_soil":            ["Loamy", "Clay Loam", "Sandy Loam"],
        "water_requirement":     "Moderate (450–650 mm/season)",
        "growth_duration_days":  "120–150 days",
        "best_regions":          ["Punjab", "Haryana", "Uttar Pradesh", "Madhya Pradesh"],
        "description":           "Cool-season cereal crop, primary food grain."
    },
    "Maize": {
        "scientific_name":       "Zea mays",
        "ideal_temperature_min": 18,
        "ideal_temperature_max": 32,
        "ideal_humidity_min":    50,
        "ideal_humidity_max":    75,
        "ideal_rainfall_mm":     800,
        "ideal_soil":            ["Loamy", "Sandy Loam", "Silt Loam"],
        "water_requirement":     "Moderate (500–800 mm/season)",
        "growth_duration_days":  "90–120 days",
        "best_regions":          ["Karnataka", "Andhra Pradesh", "Rajasthan", "Madhya Pradesh"],
        "description":           "Versatile cereal used for food, feed, and biofuel."
    },
    "Tomato": {
        "scientific_name":       "Solanum lycopersicum",
        "ideal_temperature_min": 18,
        "ideal_temperature_max": 30,
        "ideal_humidity_min":    45,
        "ideal_humidity_max":    65,
        "ideal_rainfall_mm":     600,
        "ideal_soil":            ["Loamy", "Sandy Loam", "Well-drained Clay"],
        "water_requirement":     "Moderate (400–600 mm/season)",
        "growth_duration_days":  "60–100 days",
        "best_regions":          ["Andhra Pradesh", "Maharashtra", "Karnataka", "Odisha"],
        "description":           "Warm-season vegetable crop, rich in lycopene."
    },
    "Potato": {
        "scientific_name":       "Solanum tuberosum",
        "ideal_temperature_min": 10,
        "ideal_temperature_max": 24,
        "ideal_humidity_min":    50,
        "ideal_humidity_max":    70,
        "ideal_rainfall_mm":     500,
        "ideal_soil":            ["Sandy Loam", "Loamy", "Well-drained Soil"],
        "water_requirement":     "Moderate (500–700 mm/season)",
        "growth_duration_days":  "70–120 days",
        "best_regions":          ["Uttar Pradesh", "West Bengal", "Bihar", "Punjab"],
        "description":           "Cool-season root vegetable, major carbohydrate source."
    },
    "Cotton": {
        "scientific_name":       "Gossypium hirsutum",
        "ideal_temperature_min": 21,
        "ideal_temperature_max": 37,
        "ideal_humidity_min":    40,
        "ideal_humidity_max":    60,
        "ideal_rainfall_mm":     700,
        "ideal_soil":            ["Black Cotton Soil", "Loamy", "Sandy Loam"],
        "water_requirement":     "Moderate–High (700–1200 mm/season)",
        "growth_duration_days":  "150–180 days",
        "best_regions":          ["Gujarat", "Maharashtra", "Telangana", "Andhra Pradesh"],
        "description":           "Fiber crop, thrives in warm, semi-arid climates."
    },
    "Soybean": {
        "scientific_name":       "Glycine max",
        "ideal_temperature_min": 20,
        "ideal_temperature_max": 30,
        "ideal_humidity_min":    55,
        "ideal_humidity_max":    75,
        "ideal_rainfall_mm":     700,
        "ideal_soil":            ["Loamy", "Clay Loam", "Well-drained Soil"],
        "water_requirement":     "Moderate (450–700 mm/season)",
        "growth_duration_days":  "100–150 days",
        "best_regions":          ["Madhya Pradesh", "Maharashtra", "Rajasthan"],
        "description":           "Protein-rich legume crop, used for oil and meal."
    }
}

DISEASE_DATABASE = {
    "Tomato Early Blight": {
        "crop": "Tomato", "pathogen": "Alternaria solani (Fungal)",
        "symptoms": "Dark brown spots with concentric rings on leaves, yellowing around spots",
        "recommended_medicine": ["Chlorothalonil (Bravo 500)", "Mancozeb (Dithane M-45)", "Azoxystrobin (Amistar)"],
        "prevention": ["Avoid overhead irrigation", "Remove infected leaves immediately",
                       "Maintain proper plant spacing", "Apply preventive fungicide every 7–10 days"],
        "severity": "Moderate–High"
    },
    "Tomato Late Blight": {
        "crop": "Tomato", "pathogen": "Phytophthora infestans (Oomycete)",
        "symptoms": "Water-soaked lesions turning brown-black, white mold on underside",
        "recommended_medicine": ["Metalaxyl + Mancozeb (Ridomil Gold)", "Cymoxanil (Curzate)", "Copper oxychloride"],
        "prevention": ["Plant certified disease-free seedlings", "Avoid wet humid conditions",
                       "Apply copper-based fungicide preventively", "Destroy infected plants completely"],
        "severity": "High"
    },
    "Tomato Leaf Mold": {
        "crop": "Tomato", "pathogen": "Passalora fulva (Fungal)",
        "symptoms": "Yellow patches on upper leaf surface, olive-green mold underneath",
        "recommended_medicine": ["Chlorothalonil", "Mancozeb", "Copper-based fungicides"],
        "prevention": ["Improve greenhouse ventilation", "Reduce humidity", "Remove infected leaves"],
        "severity": "Moderate"
    },
    "Rice Blast": {
        "crop": "Rice", "pathogen": "Magnaporthe oryzae (Fungal)",
        "symptoms": "Diamond-shaped lesions with gray centers on leaves; neck rot",
        "recommended_medicine": ["Tricyclazole (Beam)", "Isoprothiolane (Fuji-One)", "Propiconazole (Tilt)"],
        "prevention": ["Use blast-resistant varieties", "Avoid excessive nitrogen",
                       "Maintain proper water management", "Apply fungicide at boot leaf stage"],
        "severity": "High"
    },
    "Rice Brown Spot": {
        "crop": "Rice", "pathogen": "Bipolaris oryzae (Fungal)",
        "symptoms": "Oval brown spots with gray/white center surrounded by yellow halo",
        "recommended_medicine": ["Mancozeb (Indofil M-45)", "Edifenphos (Hinosan)", "Propiconazole"],
        "prevention": ["Balanced fertilization", "Treat seeds with fungicide before sowing",
                       "Ensure proper drainage"],
        "severity": "Moderate"
    },
    "Rice Bacterial Blight": {
        "crop": "Rice", "pathogen": "Xanthomonas oryzae pv. oryzae (Bacterial)",
        "symptoms": "Water-soaked to yellow stripes on leaf margins, wilting",
        "recommended_medicine": ["Copper oxychloride", "Streptomycin sulfate", "Bactericide sprays"],
        "prevention": ["Use resistant varieties", "Avoid excess nitrogen", "Drain fields during outbreaks"],
        "severity": "High"
    },
    "Wheat Rust (Stem Rust)": {
        "crop": "Wheat", "pathogen": "Puccinia graminis (Fungal)",
        "symptoms": "Reddish-brown oval pustules on stems and leaves",
        "recommended_medicine": ["Propiconazole (Tilt 25 EC)", "Tebuconazole (Folicur)", "Triadimefon"],
        "prevention": ["Plant rust-resistant varieties", "Apply fungicide at first sign",
                       "Monitor crops during humid weather"],
        "severity": "High"
    },
    "Wheat Powdery Mildew": {
        "crop": "Wheat", "pathogen": "Blumeria graminis (Fungal)",
        "symptoms": "White powdery coating on leaves and stems; yellowing below",
        "recommended_medicine": ["Sulfur dust/wettable sulfur", "Propiconazole (Tilt)", "Triadimenol"],
        "prevention": ["Grow resistant varieties", "Avoid excessive nitrogen",
                       "Ensure proper plant spacing"],
        "severity": "Moderate"
    },
    "Wheat Loose Smut": {
        "crop": "Wheat", "pathogen": "Ustilago tritici (Fungal)",
        "symptoms": "Entire ear replaced by black powdery spore mass",
        "recommended_medicine": ["Carboxin + Thiram (Vitavax)", "Tebuconazole seed treatment"],
        "prevention": ["Use smut-free certified seeds", "Treat seeds before sowing",
                       "Hot water seed treatment"],
        "severity": "High"
    },
    "Potato Late Blight": {
        "crop": "Potato", "pathogen": "Phytophthora infestans (Oomycete)",
        "symptoms": "Brown lesions on leaves and tubers; white sporulation in humid conditions",
        "recommended_medicine": ["Metalaxyl (Ridomil MZ)", "Cymoxanil + Famoxadone", "Chlorothalonil"],
        "prevention": ["Use certified disease-free seed potatoes", "Apply protectant fungicide early",
                       "Maintain proper field drainage", "Avoid overhead irrigation"],
        "severity": "Very High"
    },
    "Maize Northern Leaf Blight": {
        "crop": "Maize", "pathogen": "Setosphaeria turcica (Fungal)",
        "symptoms": "Long elliptical tan/gray lesions on leaves running along veins",
        "recommended_medicine": ["Azoxystrobin (Amistar)", "Propiconazole (Tilt)", "Mancozeb"],
        "prevention": ["Plant resistant hybrids", "Rotate crops with non-host crops",
                       "Apply foliar fungicide at silking stage"],
        "severity": "Moderate–High"
    },
    "Maize Gray Leaf Spot": {
        "crop": "Maize", "pathogen": "Cercospora zeae-maydis (Fungal)",
        "symptoms": "Rectangular gray to tan lesions with parallel edges on leaves",
        "recommended_medicine": ["Strobilurin fungicides", "Triazole fungicides", "Mancozeb"],
        "prevention": ["Use resistant hybrids", "Crop rotation", "Manage crop residues"],
        "severity": "Moderate"
    },
    "Cotton Bollworm": {
        "crop": "Cotton", "pathogen": "Helicoverpa armigera (Insect Pest)",
        "symptoms": "Circular holes in bolls, entry/exit holes with frass, damaged lint",
        "recommended_medicine": ["Emamectin benzoate (Proclaim)", "Spinosad (Tracer)", "Chlorpyrifos"],
        "prevention": ["Use Bt cotton varieties", "Install pheromone traps",
                       "Introduce natural predators", "Spray neem-based pesticides"],
        "severity": "High"
    },
    "Soybean Rust": {
        "crop": "Soybean", "pathogen": "Phakopsora pachyrhizi (Fungal)",
        "symptoms": "Small tan/brown lesions on leaves, yellow halo, defoliation",
        "recommended_medicine": ["Trifloxystrobin + Cyproconazole", "Azoxystrobin", "Tebuconazole"],
        "prevention": ["Plant early-maturing varieties", "Monitor regularly",
                       "Apply fungicide preventively during humid conditions"],
        "severity": "High"
    },
    "Healthy": {
        "crop": "General", "pathogen": "None",
        "symptoms": "No visible disease symptoms detected",
        "recommended_medicine": [],
        "prevention": ["Continue regular crop monitoring", "Maintain balanced fertilization",
                       "Ensure proper irrigation practices", "Practice integrated pest management (IPM)"],
        "severity": "None"
    }
}

REGION_SOIL_MAP = {
    "Punjab":           "Sandy Loam",
    "Haryana":          "Loamy",
    "Uttar Pradesh":    "Alluvial / Loamy",
    "Bihar":            "Alluvial / Loamy",
    "West Bengal":      "Alluvial / Clay",
    "Odisha":           "Red Laterite / Alluvial",
    "Andhra Pradesh":   "Black Cotton / Red Loamy",
    "Telangana":        "Black Cotton Soil",
    "Karnataka":        "Red Loamy / Black Cotton",
    "Tamil Nadu":       "Sandy Loam / Clay",
    "Maharashtra":      "Black Cotton Soil",
    "Gujarat":          "Black Cotton / Sandy",
    "Madhya Pradesh":   "Black Cotton / Red Loamy",
    "Rajasthan":        "Sandy / Desert Soil",
    "Chhattisgarh":     "Red Laterite",
    "Jharkhand":        "Red Laterite",
    "Himachal Pradesh": "Mountain / Sandy Loam",
    "Uttarakhand":      "Mountain / Alluvial",
    "Assam":            "Alluvial / Clay",
    "Kerala":           "Laterite / Sandy",
    "default":          "Loamy"
}

CROP_LABELS = ["Rice", "Wheat", "Maize", "Tomato", "Potato", "Cotton", "Soybean"]

DISEASE_LABELS = [
    "Healthy",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Tomato Leaf Mold",
    "Rice Blast",
    "Rice Brown Spot",
    "Rice Bacterial Blight",
    "Wheat Rust (Stem Rust)",
    "Wheat Powdery Mildew",
    "Wheat Loose Smut",
    "Potato Late Blight",
    "Maize Northern Leaf Blight",
    "Maize Gray Leaf Spot",
    "Cotton Bollworm",
    "Soybean Rust"
]