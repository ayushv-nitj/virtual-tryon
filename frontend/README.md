# Virtual Try-On AI Frontend

A modern, dark-themed web application for AI-powered virtual clothing try-on.

## 🎨 Features

- **Modern Dark Theme** - Sleek gradient design with smooth animations
- **Real-time Processing** - Live progress updates during AI inference
- **Responsive Design** - Works on desktop, tablet, and mobile
- **Model Status Display** - Shows which AI modules are loaded
- **Download Results** - Save try-on images directly
- **Error Handling** - Graceful fallbacks and user-friendly messages

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Trained model weights in `../weights/` directory
- Virtual try-on pipeline installed

### Installation

1. **Install dependencies:**
```bash
cd frontend
pip install -r requirements.txt
```

2. **Run the application:**
```bash
streamlit run app.py
```

3. **Open in browser:**
```
http://localhost:8501
```

## 📁 Project Structure

```
frontend/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── assets/            # Static assets (optional)
```

## 🎛️ Usage

1. **Upload Images:**
   - Person image: Clear, front-facing photo
   - Garment image: Clothing item on plain background

2. **Generate Try-On:**
   - Click "Generate Try-On" button
   - Watch real-time progress updates
   - View the AI-generated result

3. **Download Result:**
   - Click "Download Result" to save the image
   - Image saved as PNG format

## 🔧 Configuration

### Model Weights
The app automatically detects available model weights:

- `../weights/segmentation/unet.pth` - Segmentation model
- `../weights/warping/gmm_best.pth` - Warping model  
- `../weights/synthesis/generator_best.pth` - Synthesis model

### Performance
- **Expected inference time**: 1-2 seconds (with all trained weights)
- **Image size**: Automatically resized to 192×256 pixels
- **Supported formats**: JPG, JPEG, PNG

## 🎨 Customization

### Theme Colors
Edit the CSS in `app.py` to customize colors:
```css
/* Primary gradient */
background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1);

/* Accent colors */
border-color: #4ecdc4;  /* Teal */
hover-color: #ff6b6b;   /* Coral */
```

### Layout
Modify the column layout:
```python
col1, col2, col3 = st.columns([1, 1, 1])  # Equal width
col1, col2, col3 = st.columns([2, 1, 2])  # Custom ratios
```

## 🐛 Troubleshooting

### Common Issues

**"Pipeline loading error"**
- Ensure model weights are in correct directories
- Check file permissions
- Verify PyTorch installation

**"Slow inference"**
- Check if GPU is available: `torch.cuda.is_available()`
- Reduce image size for faster processing
- Ensure sufficient RAM (8GB+ recommended)

**"Upload errors"**
- Supported formats: JPG, JPEG, PNG
- Maximum file size: 200MB (Streamlit default)
- Check image is not corrupted

### Performance Optimization

1. **GPU Acceleration:**
```python
# Check GPU availability
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
```

2. **Memory Management:**
```python
# Clear cache between runs
torch.cuda.empty_cache()
```

## 🚀 Deployment

### Local Development
```bash
streamlit run app.py --server.port 8501
```

### Production Deployment

**Streamlit Cloud:**
1. Push code to GitHub
2. Connect repository to Streamlit Cloud
3. Deploy with one click

**Docker:**
```dockerfile
FROM python:3.9-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

**Heroku:**
```bash
# Create Procfile
echo "web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0" > Procfile
```

## 📊 Analytics

The app tracks:
- Inference times
- Model loading status
- Error rates
- User interactions

## 🔒 Security

- No user data is stored permanently
- Temporary files are cleaned up automatically
- All processing happens locally
- No external API calls for inference

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Streamlit team for the amazing framework
- PyTorch community for deep learning tools
- VITON dataset creators for training data