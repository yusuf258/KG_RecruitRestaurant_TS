@echo off
chcp 65001 > nul
echo Starting 12_RecruitRestaurant_TS on port 8512...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\12_RecruitRestaurant_TS"
streamlit run streamlit_app.py --server.port=8512 --server.headless false
pause
