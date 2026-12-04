
echo "Setting up virtual environment ..."

sudo apt install -y python3-venv

[-d venv] || python3 -m venv venv

source venv/bin/activate

echo "Installing libraries ..."

pip install --upgrade pip

pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel

python3 setup_folders.py

echo "Downloading Titanic dataset ..."

[ -f src/data/raw/titanic.csv ] || wget -O src/data/raw/titanic.csv https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv

echo "setup complete"