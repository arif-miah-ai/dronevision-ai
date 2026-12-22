# DroneVision AI — প্রথমে যা করবে

1. ZIP extract করে dronevision-ai folder-এ প্রবেশ করো।
2. Anaconda Prompt খুলে README.md-এর Local setup commands চালাও। GPU প্রয়োজন নেই।
3. VS Code-এ Python interpreter হিসেবে dronevision-ai environment নির্বাচন করো।
4. python -m unittest discover -s tests -v চালাও।
5. Terminal 1: python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
6. Browser-এ http://127.0.0.1:8000/docs খুলে নিজের অনুমতিপ্রাপ্ত image দিয়ে /predict test করো।
7. Terminal 2: conda activate dronevision-ai, তারপর python -m streamlit run app.py
8. http://localhost:8501 থেকে dashboard test করো।
9. সবকিছু কাজ করলে README-এর GitHub, Docker, Render ও Streamlit Cloud instructions অনুসরণ করো।

V1-এর আসল best.pt আছে। নতুন করে train বা dataset download করতে হবে না।
V2 আসলে models/best.pt, configs/inference.json, results/metrics.json ও training report update করবে।
Render free plan-এ RAM কম হওয়ার কারণে inference fail করতে পারে; logs দেখবে। Model accuracy সীমিত এবং counts অনুমাননির্ভর।
