
echo "Setting up virtual environment ..."

sudo apt install -y python3-venv

[-d venv] || python3 -m venv venv

source venv/bin/activate

echo "Installing libraries ..."

pip install --upgrade pip

pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel

python3 setup_folders.py

python3 download_raw_data.py

echo "setup complete"