import google.generativeai as genai

genai.configure(api_key="AIzaSyA-lXlydaZ837XaIkwOBqtlsfxKhC7t6uQ")

model = genai.GenerativeModel("gemini-2.0-flash")
response = model.generate_content("Say hello!")
print(response.text)