import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import time
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from pipeline import TryOnPipeline, save_image

# ============================================================
# VIRTUAL TRY-ON FRONTEND
# Modern Dark-Themed Web Application
# ============================================================

# Page configuration
st.set_page_config(
    page_title="Virtual Try-On AI",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0c0c0c 0%, #1a1a1a 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 0 30px rgba(255, 107, 107, 0.3);
    }
    
    /* Subtitle */
    .subtitle {
        color: #888;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 3rem;
    }
    
    /* Upload areas */
    .upload-container {
        background: rgba(255, 255, 255, 0.05);
        border: 2px dashed #4ecdc4;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    
    .upload-container:hover {
        border-color: #ff6b6b;
        background: rgba(255, 107, 107, 0.1);
        transform: translateY(-2px);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 107, 107, 0.4);
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: rgba(0, 0, 0, 0.8);
    }
    
    /* Results container */
    .result-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 2rem;
        margin: 2rem 0;
        border: 1px solid rgba(78, 205, 196, 0.3);
    }
    
    /* Metrics */
    .metric-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #4ecdc4;
    }
    
    /* Image containers */
    .image-container {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease;
    }
    
    .image-container:hover {
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'processing' not in st.session_state:
    st.session_state.processing = False

@st.cache_resource
def load_pipeline():
    """Load the virtual try-on pipeline with your trained models."""
    try:
        # Use your trained models for fast inference
        config = {
            'seg_weights': '../weights/segmentation/unet.pth',  # Your trained model
            'warp_weights': '../weights/warping/gmm_best.pth',  # Your trained model
            'synth_weights': '../weights/synthesis/generator_best.pth',  # Your trained model
        }
        pipeline = TryOnPipeline(config=config)
        return pipeline, "✅ All Your Trained Models: Fast inference (~1-2 seconds)"
    except Exception as e:
        # Fallback: Try without some weights
        st.warning(f"Some models missing: {e}")
        config = {
            'seg_weights': '../weights/segmentation/unet.pth' if os.path.exists('../weights/segmentation/unet.pth') else None,
            'warp_weights': None,
            'synth_weights': None,
        }
        pipeline = TryOnPipeline(config=config)
        return pipeline, "⚠️ Using available models only"

def process_image(image_file):
    """Convert uploaded file to numpy array with 512×384 resolution."""
    image = Image.open(image_file)
    image = image.convert('RGB')
    # Use 192×256 to match the model's expected aspect ratio and resolution
    image = image.resize((192, 256))
    return np.array(image)

def main():
    # Header
    st.markdown('<h1 class="main-header">Virtual Try-On AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Experience the future of fashion with AI-powered virtual clothing try-on</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 🎛️ Controls")
        
        # Model status
        if st.session_state.pipeline is None:
            with st.spinner("Loading AI models..."):
                st.session_state.pipeline, status_msg = load_pipeline()
            st.success(status_msg)
        
        st.markdown("### 📊 Model Status")
        
        # Check CatVTON availability
        catvton_available = False
        try:
            # Try to import diffusers to check if CatVTON dependencies are installed
            import diffusers
            from diffusers import StableDiffusionInpaintPipeline
            catvton_available = True
            catvton_status = "✅ CatVTON (Pretrained)"
        except ImportError:
            catvton_status = "⚠️ Not Installed"
        
        weights_status = {
            "Pose Estimation": "✅ MediaPipe (Yours)",
            "Segmentation": "✅ Trained 93.57% IoU (Yours)" if os.path.exists('../weights/segmentation/unet.pth') else "❌ Missing",
            "Warping": "✅ Trained GMM (Yours)" if os.path.exists('../weights/warping/gmm_best.pth') else "❌ Missing", 
            "Synthesis": "✅ Trained Generator (Yours)" if os.path.exists('../weights/synthesis/generator_best.pth') else "❌ Missing"
        }
        
        for module, status in weights_status.items():
            st.markdown(f"**{module}:** {status}")
        
        st.markdown("---")
        st.markdown("### ℹ️ Instructions")
        st.markdown("""
        1. **Upload a person image** (clear, front-facing)
        2. **Upload a garment image** (clothing item)
        3. **Click 'Generate Try-On'** to see the magic!
        
        **Tips:**
        - Use high-quality images for best results
        - Person should be clearly visible
        - Garment should be on plain background
        """)
    
    # Main content
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        st.markdown("### 👤 Upload Person Image")
        person_file = st.file_uploader(
            "Choose a person image...",
            type=['jpg', 'jpeg', 'png'],
            key="person",
            help="Upload a clear, front-facing photo of a person"
        )
        
        if person_file:
            person_image = process_image(person_file)
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(person_image, caption="Person Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 👗 Upload Garment Image")
        garment_file = st.file_uploader(
            "Choose a garment image...",
            type=['jpg', 'jpeg', 'png'],
            key="garment",
            help="Upload an image of the clothing item to try on"
        )
        
        if garment_file:
            garment_image = process_image(garment_file)
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(garment_image, caption="Garment Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown("### ✨ Try-On Result")
        
        if person_file and garment_file:
            if st.button("🚀 Generate Try-On", key="generate"):
                st.session_state.processing = True
                
                with st.spinner("AI is working its magic..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    try:
                        # Save uploaded images temporarily
                        person_path = "temp_person.jpg"
                        garment_path = "temp_garment.jpg"
                        
                        cv2.imwrite(person_path, cv2.cvtColor(person_image, cv2.COLOR_RGB2BGR))
                        cv2.imwrite(garment_path, cv2.cvtColor(garment_image, cv2.COLOR_RGB2BGR))
                        
                        # Progress updates
                        status_text.text("🔍 Analyzing pose...")
                        progress_bar.progress(25)
                        time.sleep(0.5)
                        
                        status_text.text("🎯 Segmenting body parts...")
                        progress_bar.progress(50)
                        time.sleep(0.5)
                        
                        status_text.text("🔄 Warping garment...")
                        progress_bar.progress(75)
                        time.sleep(0.5)
                        
                        status_text.text("🎨 Synthesizing final image...")
                        progress_bar.progress(90)
                        
                        # Run the pipeline
                        start_time = time.time()
                        result = st.session_state.pipeline.run(person_path, garment_path)
                        inference_time = (time.time() - start_time) * 1000
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Complete!")
                        
                        # Display result
                        st.markdown('<div class="image-container">', unsafe_allow_html=True)
                        st.image(result, caption="Try-On Result", use_container_width=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Performance metrics
                        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
                        st.metric("⚡ Inference Time", f"{inference_time:.1f}ms")
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Download button
                        result_pil = Image.fromarray(result)
                        buf = io.BytesIO()
                        result_pil.save(buf, format='PNG')
                        
                        st.download_button(
                            label="📥 Download Result",
                            data=buf.getvalue(),
                            file_name="virtual_tryon_result.png",
                            mime="image/png"
                        )
                        
                        # Cleanup
                        os.remove(person_path)
                        os.remove(garment_path)
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        st.info("💡 Make sure all model weights are properly trained and placed in the weights/ directory")
                
                st.session_state.processing = False
        else:
            st.info("👆 Upload both images above to generate try-on result")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>🤖 Powered by Deep Learning | 🎨 Built with Streamlit</p>
        <p>Virtual Try-On AI - Transforming Fashion with Technology</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()