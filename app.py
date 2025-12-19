from flask import Flask, render_template, request
import os
from dotenv import load_dotenv
import re
from datetime import datetime
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

app = Flask(__name__)

# -------------------------------
# LOAD ENVIRONMENT VARIABLES
# -------------------------------
load_dotenv()

# Initialize model and tokenizer
MODEL_NAME = "google/flan-t5-small"
print(f"Loading model {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)
print(f"Model {MODEL_NAME} loaded successfully")


# -------------------------------
# AI RECIPE GENERATION FUNCTION
# -------------------------------
def generate_recipe(ingredients, cuisine, diet):
    # Normalize ingredients into a clean list for both prompting and fallback
    ingredient_list = [i.strip() for i in str(ingredients).split(",") if i.strip()]
    ingredients_str = ", ".join(ingredient_list) if ingredient_list else str(ingredients).strip()

    # Strong, structured prompt tuned for flan-t5-small
    prompt = f"""You are an experienced Indian home chef.

Create a detailed and authentic {diet} {cuisine} recipe
using ONLY the following ingredients:
{ingredients_str}

Rules you MUST follow:
- Give a SPECIFIC and realistic recipe name
  (e.g., “South Indian Chicken Rice”, “Tomato Onion Masala”)
- Do NOT use generic names like “Indian Dish”
- Do NOT invent exotic ingredients
- Allow basic kitchen items (oil, salt, water)
- Each cooking step must clearly mention:
  - what to do
  - heat level
  - time duration
- Avoid vague phrases like “cook until done”
- Do NOT include UI text such as “Print Recipe”

Return the recipe in EXACTLY this format:

Recipe Name:
<clear, specific dish name>

Cooking Time:
<total time in minutes>

Difficulty:
Easy or Medium

Ingredients:
- ingredient name – quantity
- ingredient name – quantity

Instructions:
1. Step with clear action, heat level, and time.
2. Step with cooking technique and timing.
3. Final step with resting or serving suggestion.
"""

    generated_text = ""

    try:
        # Generate text using the local model
        result = pipe(
            prompt,
            max_length=512,
            num_return_sequences=1,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            do_sample=True,
        )

        if result and len(result) > 0:
            generated_text = result[0].get("generated_text", "").strip()
            print("\n=== GENERATED RECIPE ===")
            print(generated_text)
            print("======================\n")

            # Only accept model output if it looks like a structured recipe
            if generated_text:
                lt = generated_text.lower()
                if "recipe name:" in lt and "ingredients:" in lt and "instructions:" in lt:
                    return generated_text
                else:
                    print("Generated text missing required sections; falling back to simple recipe.")

    except Exception as e:
        print(f"❌ Error generating recipe: {str(e)}")

    # Fallback: deterministic simple recipe so the app always shows content
    if not ingredient_list and ingredients_str:
        ingredient_list = [ingredients_str]
    if not ingredient_list:
        ingredient_list = ["ingredient 1"]

    fallback_ingredients_block = "\n".join(f"- {i}" for i in ingredient_list)

    # Fallback respects the same structured format expected by the parser
    fallback_recipe = (
        f"Recipe Name: {diet.title()} {cuisine.title()} Dish\n"
        "Cooking Time: 30 minutes\n"
        "Difficulty: Medium\n"
        "Ingredients:\n"
        f"{fallback_ingredients_block}\n"
        "Instructions:\n"
        "1. Heat a pan and add a little oil (1-2 minutes).\n"
        "2. Add the prepared ingredients and cook on medium heat (8-10 minutes).\n"
        "3. Stir occasionally until everything is cooked through and well combined (5 minutes).\n"
        "4. Turn off the heat and let it rest before serving (2-3 minutes)."
    )

    print("\n=== USING FALLBACK RECIPE ===")
    print(fallback_recipe)
    print("============================\n")

    return fallback_recipe


# -------------------------------
# HOME PAGE
# -------------------------------
@app.route("/")
def home():
    return render_template(
        "home.html",
        ingredients="",
        cuisine="",
        diet=""
    )


# -------------------------------
# PARSE RECIPE TEXT
# -------------------------------
def parse_recipe_text(text):
    if not text:
        return {
            "name": "Generated Recipe",
            "ingredients": ["No ingredients listed"],
            "instructions": ["No steps provided"],
            "original_text": ""
        }

    recipe = {
        "name": "Generated Recipe",
        "ingredients": [],
        "instructions": [],
        "original_text": text,
        "cooking_time": None,
        "difficulty": None,
    }

    # Split into coarse sections separated by blank lines
    sections = re.split(r'\n\s*\n', text.strip())
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        lower = section.lower()

        # Check for recipe name
        if lower.startswith('recipe name:'):
            recipe["name"] = section.split(':', 1)[1].strip()
            continue

        # Cooking time line may appear either as its own section or inline
        if lower.startswith('cooking time:'):
            recipe["cooking_time"] = section.split(':', 1)[1].strip()
            continue

        # Difficulty line
        if lower.startswith('difficulty:'):
            recipe["difficulty"] = section.split(':', 1)[1].strip()
            continue
            
        # Check for ingredients section: consume only until Instructions/Steps header
        if lower.startswith('ingredients:'):
            lines = section.split('\n')[1:]  # Skip the "Ingredients:" line itself
            for line in lines:
                raw = line.strip()
                if not raw:
                    continue
                low_line = raw.lower()
                # Stop if we reach the start of the instructions block
                if low_line.startswith('instructions:') or low_line.startswith('steps:'):
                    break

                # Clean up the line and add to ingredients
                ingredient = re.sub(r'^[\-•*]\s*', '', raw).strip()
                if ingredient:
                    recipe["ingredients"].append(ingredient)
            continue
            
        # Check for instructions/steps section: everything after the header is a candidate step
        if lower.startswith('instructions:') or lower.startswith('steps:'):
            # Remove the header line ("Instructions:" or "Steps:")
            lines = section.split('\n')[1:]
            steps_text = '\n'.join(lines)

            # Split by numbered steps or dashed bullets
            steps = re.split(r'\n\s*\d+\.\s*|\n\s*[\-•]\s*', steps_text)
            for step in steps:
                raw = step.strip()
                if not raw:
                    continue

                low_step = raw.lower()
                # Extra safety: ignore any stray headers
                if low_step.startswith('instructions:') or low_step.startswith('steps:'):
                    continue

                # Remove any remaining leading numbers or bullets
                cleaned = re.sub(r'^[\-•*]\s*', '', raw)
                cleaned = re.sub(r'^\d+[\).]?\s*', '', cleaned).strip()
                if cleaned:
                    recipe["instructions"].append(cleaned)
            continue
            
    # If we didn't find sections with headers, try to parse lines directly
    if not recipe["ingredients"] and not recipe["instructions"]:
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        in_ingredients = False
        in_steps = False
        
        for line in lines:
            line_lower = line.lower()
            if 'ingredient' in line_lower:
                in_ingredients = True
                in_steps = False
                continue
            elif 'step' in line_lower or 'instruction' in line_lower:
                in_ingredients = False
                in_steps = True
                continue
                
            if in_ingredients:
                ingredient = re.sub(r'^[\-•*]\s*', '', line).strip()
                if ingredient:
                    recipe["ingredients"].append(ingredient)
            elif in_steps:
                step = re.sub(r'^\d+[\).]?\s*', '', line).strip()
                if step:
                    recipe["instructions"].append(step)
    
    # Clean up the recipe name if it still has the "Recipe Name:" prefix
    if recipe["name"].lower().startswith('recipe name:'):
        recipe["name"] = recipe["name"].split(':', 1)[1].strip()
    
    # Ensure we have at least one item in each list
    if not recipe["ingredients"]:
        recipe["ingredients"] = ["No ingredients listed"]
    if not recipe["instructions"]:
        recipe["instructions"] = ["No steps provided"]
    
    # Add default values for missing metadata
    if not recipe.get("cooking_time"):
        recipe["cooking_time"] = "30 minutes"
    if not recipe.get("difficulty"):
        recipe["difficulty"] = "Medium"

    return recipe


# -------------------------------
# GENERATE RECIPE ROUTE
# -------------------------------
@app.route("/generate", methods=["POST"])
def generate():
    ingredients = request.form.get("ingredients", "").strip()
    cuisine = request.form.get("cuisine", "").strip()
    diet = request.form.get("diet", "").strip()

    if not all([ingredients, cuisine, diet]):
        return render_template(
            "home.html",
            error="Please fill in all fields.",
            ingredients=ingredients,
            cuisine=cuisine,
            diet=diet
        )

    ingredient_list = [i.strip() for i in ingredients.split(",") if i.strip()]
    if len(ingredient_list) < 2:
        return render_template(
            "home.html",
            error="Please enter at least 2 ingredients.",
            ingredients=", ".join(ingredient_list),
            cuisine=cuisine,
            diet=diet
        )

    print(f"\n=== GENERATING RECIPE ===")
    print(f"Cuisine: {cuisine}")
    print(f"Diet: {diet}")
    print(f"Ingredients: {', '.join(ingredient_list)}")
    
    recipe_text = generate_recipe(ingredients, cuisine, diet)
    
    if not recipe_text:
        return render_template(
            "home.html",
            error="Failed to generate recipe. Please try again.",
            ingredients=", ".join(ingredient_list),
            cuisine=cuisine,
            diet=diet
        )

    print("\n=== PARSED RECIPE ===")
    recipe = parse_recipe_text(recipe_text)
    print(f"Recipe Name: {recipe['name']}")
    print(f"Ingredients: {recipe['ingredients']}")
    print(f"Instructions: {recipe['instructions']}")
    
    # Add metadata
    recipe["generated_at"] = datetime.now().strftime("%B %d, %Y")
    recipe["cuisine"] = cuisine.capitalize()
    recipe["diet"] = diet.capitalize()
    
    # Ensure all required fields exist
    if not recipe.get("cooking_time"):
        recipe["cooking_time"] = "30 minutes"
    if not recipe.get("difficulty"):
        recipe["difficulty"] = "Medium"

    return render_template("result.html", recipe=recipe)


# -------------------------------
# ERROR HANDLERS
# -------------------------------
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("500.html"), 500


# -------------------------------
# RUN APPLICATION
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
