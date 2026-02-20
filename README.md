# RecycleVision ♻️

RecycleVision is an AI-powered image classification system designed to help automate waste sorting. It classifies garbage images into 6 categories with high confidence using Transfer Learning (MobileNetV2).

## 🚀 Features
- **Multi-class Classification**: Identifies Cardboard, Glass, Metal, Paper, Plastic, and Trash.
- **Handling Data Imbalance**: Uses balanced class weights to improve performance on minority classes.
- **Interactive UI**: User-friendly Streamlit web interface for image uploads and real-time predictions.
- **Performance Analytics**: Traceable training logs and confusion matrix reports.

## 🛠️ Project Structure
- `app/`: Streamlit web application.
- `src/`: Core Python modules (data loading, model architecture, training, evaluation).
- `data/`: (Local only) Raw dataset.
- `models/`: (Local only) Trained model checkpoints.

## 📦 Installation & Usage
1. **Clone the repo**:
   ```bash
   git clone https://github.com/your-username/RecycleVision.git
   cd RecycleVision
   ```
2. **Setup Virtual Environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the App**:
   ```bash
   streamlit run app/app.py
   ```

## 📊 Performance
The model achieved ~73% validation accuracy after 5 epochs, with improved sensitivity for the "Trash" class through class weighting.
