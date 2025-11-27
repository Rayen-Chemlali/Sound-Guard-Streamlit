import streamlit as st
import os
from datetime import datetime
import pandas as pd
from config import *
from utils import *

# Page configuration
st.set_page_config(
    page_title="Sound Guard - Audio Anomaly Detection",
    page_icon="data:image/svg+xml,<svg width='180' height='180' viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'><rect width='180' height='180' rx='37' fill='%230056b3'/><rect x='59' y='72' width='14' height='36' rx='4' fill='white'/><rect x='83' y='54' width='14' height='72' rx='4' fill='white'/><rect x='107' y='72' width='14' height='36' rx='4' fill='white'/></svg>",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f8ff;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .normal {
        border-left-color: #2ecc71;
        background-color: #e8f8f5;
    }
    .abnormal {
        border-left-color: #e74c3c;
        background-color: #fadbd8;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 0.5rem;
        font-weight: 600;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        text-align: right;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    .history-card {
        padding: 1rem;
        border-radius: 10px;
        background-color: #f8f9fa;
        border: 2px solid #dee2e6;
        margin: 0.5rem 0;
        cursor: pointer;
        transition: all 0.3s;
    }
    .history-card:hover {
        border-color: #1f77b4;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    /* Modern Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px;
        color: #495057;
        font-weight: 500;
        font-size: 16px;
        padding: 10px 20px;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #e9ecef;
        color: #0056b3;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #0056b3 !important;
        color: white !important;
        box-shadow: 0 2px 8px rgba(0, 86, 179, 0.3);
    }
    
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 2rem;
    }
    
    /* Smooth scrolling */
    html {
        scroll-behavior: smooth;
    }
    
    /* Modern card styling */
    div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlock"] {
        background-color: white;
        border-radius: 10px;
        padding: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'model' not in st.session_state:
    st.session_state.model = None
    # Load model automatically on first run
    try:
        if os.path.exists(MODEL_PATH):
            st.session_state.model = load_model_from_path(MODEL_PATH)
        else:
            st.session_state.model_error = f"Model file not found at: {MODEL_PATH}"
    except Exception as e:
        st.session_state.model_error = f"Error loading model: {str(e)}"
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'selected_analysis' not in st.session_state:
    st.session_state.selected_analysis = None

# Sidebar
with st.sidebar:
    # Logo
    st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <svg width="120" height="120" viewBox="0 0 180 180" fill="none" xmlns="http://www.w3.org/2000/svg">
              <g clip-path="url(#clip0_soundguard)">
                <rect width="180" height="180" rx="37" fill="#0056b3" />
                <g fill="white">
                   <rect x="59" y="72" width="14" height="36" rx="4" />
                   <rect x="83" y="54" width="14" height="72" rx="4" />
                   <rect x="107" y="72" width="14" height="36" rx="4" />
                </g>
              </g>
              <defs>
                <clipPath id="clip0_soundguard">
                  <rect width="180" height="180" fill="white" />
                </clipPath>
              </defs>
            </svg>
            <h2 style="color: #0056b3; margin-top: 0.5rem;">Sound Guard</h2>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("#### 📋 About Sound Guard")
    st.info("""
    This platform analyzes machine sounds to help you detect mechanical issues early.
    
    You can add a machine, upload its sound recordings, and the system will automatically 
    identify possible problems such as Pump or Fan faults.
    
    After each upload, the AI shows its predictions, and you can adjust the problem states 
    manually if needed.
    
    Use the filters to quickly view machines with specific issues. All sounds and diagnoses 
    are saved so you can track machine health over time.
    
    **Supported Classifications:**
    - ✅ Normal
    - ⚠️ Abnormal Pump
    - 🌀 Abnormal Fan
    """)
    
    st.markdown("#### 🎯 How to Use")
    st.markdown("""
    1. **Load Model**: Upload your trained .keras model
    2. **Upload Audio**: Choose audio file(s)
    3. **Analyze**: Click predict to get results
    4. **View History**: Check all past analyses
    5. **Filter**: Search by classification type
    6. **Chat**: Ask the assistant for help
    """)
    
    st.markdown("---")
    st.markdown("#### 👥 Made By")
    st.markdown("""
    - **Lina Mahfoudhi**
    - **Ghaith Hammami**
    - **Rayen Chemlali**
    - **Rayen Besbes**
    - **Ahmed Toufahi**
    - **Raed Saidi**
    """)
    
    # Statistics
    if st.session_state.analysis_history:
        st.markdown("---")
        st.markdown("#### 📊 Statistics")
        total = len(st.session_state.analysis_history)
        st.metric("Total Analyses", total)
        
        # Count by overall classification
        normal_count = sum(1 for a in st.session_state.analysis_history if a['overall_class'] == 'normal')
        abnormal_pump_count = sum(1 for a in st.session_state.analysis_history if a['overall_class'] == 'abnormal-pump')
        abnormal_fan_count = sum(1 for a in st.session_state.analysis_history if a['overall_class'] == 'abnormal-fan')
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Normal", normal_count)
        col2.metric("Abnormal Pump", abnormal_pump_count)
        col3.metric("Abnormal Fan", abnormal_fan_count)

# Main content
st.markdown("""
<div style="text-align: center; margin-bottom: 1rem; padding: 0.5rem 0;">
    <svg width="50" height="50" viewBox="0 0 180 180" fill="none" xmlns="http://www.w3.org/2000/svg" style="display: inline-block; vertical-align: middle; margin-right: 0.75rem;">
      <g clip-path="url(#clip0_main)">
        <rect width="180" height="180" rx="37" fill="#0056b3" />
        <g fill="white">
           <rect x="59" y="72" width="14" height="36" rx="4" />
           <rect x="83" y="54" width="14" height="72" rx="4" />
           <rect x="107" y="72" width="14" height="36" rx="4" />
        </g>
      </g>
      <defs>
        <clipPath id="clip0_main">
          <rect width="180" height="180" fill="white" />
        </clipPath>
      </defs>
    </svg>
    <span style="font-size: 1.8rem; font-weight: bold; color: #1f77b4; vertical-align: middle;">Sound Guard - Audio Anomaly Detection</span>
</div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["Detection", "History", "AI Assistant"])

with tab1:
    if st.session_state.model is None:
        st.warning(f"⚠️ Model not loaded. Please ensure `{MODEL_PATH}` exists in the same directory as this script.")
        if 'model_error' in st.session_state:
            st.error(st.session_state.model_error)
    else:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown('<div class="sub-header">Upload Audio File</div>', unsafe_allow_html=True)
            uploaded_audio = st.file_uploader(
                "Choose an audio file",
                type=['wav', 'mp3', 'ogg', 'flac'],
                help="Upload audio from industrial equipment (pump or fan)",
                key="audio_uploader"
            )
            
            # Clear display when new file is uploaded
            if uploaded_audio is not None:
                if 'last_uploaded_file' not in st.session_state or st.session_state.last_uploaded_file != uploaded_audio.name:
                    st.session_state.last_uploaded_file = uploaded_audio.name
                    # Clear current display
                    if 'current_results' in st.session_state:
                        del st.session_state.current_results
                    if 'current_images' in st.session_state:
                        del st.session_state.current_images
                
                st.audio(uploaded_audio)
                
                if st.button("🔍 Analyze Audio", use_container_width=True):
                    with st.spinner("Processing audio..."):
                        import tempfile
                        # Save uploaded file temporarily
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_audio:
                            tmp_audio.write(uploaded_audio.read())
                            tmp_audio_path = tmp_audio.name
                        
                        try:
                            # Predict
                            results, images = predict_audio(tmp_audio_path, st.session_state.model)
                            
                            # Determine overall classification (most common prediction)
                            class_counts = {}
                            for r in results:
                                cls = r['class']
                                class_counts[cls] = class_counts.get(cls, 0) + 1
                            overall_class = max(class_counts, key=class_counts.get)
                            
                            # Check if this file was already analyzed
                            existing_index = None
                            for idx, analysis in enumerate(st.session_state.analysis_history):
                                if analysis['filename'] == uploaded_audio.name:
                                    existing_index = idx
                                    break
                            
                            # Create analysis record
                            analysis_record = {
                                'id': existing_index if existing_index is not None else len(st.session_state.analysis_history),
                                'filename': uploaded_audio.name,
                                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'results': results,
                                'images': images,
                                'overall_class': overall_class,
                                'num_segments': len(results)
                            }
                            
                            # Update existing or add new
                            if existing_index is not None:
                                st.session_state.analysis_history[existing_index] = analysis_record
                                st.info(f"ℹ️ Updated existing analysis for '{uploaded_audio.name}'")
                            else:
                                st.session_state.analysis_history.append(analysis_record)
                                st.success(f"✅ Analysis saved! Overall Classification: **{overall_class.upper()}**")
                            
                            # Display results
                            st.markdown('<div class="sub-header">Prediction Results</div>', unsafe_allow_html=True)
                            
                            for result in results:
                                class_type = "normal" if result['class'] == "normal" else "abnormal"
                                st.markdown(f"""
                                <div class="prediction-box {class_type}">
                                    <h4>Segment {result['segment']} ({result['time_range']})</h4>
                                    <p style="font-size: 1.2rem; font-weight: bold;">
                                        Prediction: {result['class'].upper()}
                                    </p>
                                    <p>Confidence: {result['confidence']:.2%}</p>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Probability bars
                                for i, class_name in enumerate(CLASS_NAMES):
                                    prob = result['probabilities'][i]
                                    st.progress(prob, text=f"{class_name}: {prob:.2%}")
                            
                            # Store current results for Grad-CAM
                            st.session_state.current_results = results
                            st.session_state.current_images = images
                            
                        except Exception as e:
                            st.error(f"❌ Error during prediction: {str(e)}")
                        finally:
                            os.unlink(tmp_audio_path)
        
        with col2:
            if 'current_results' in st.session_state and 'current_images' in st.session_state:
                st.markdown('<div class="sub-header">Grad-CAM Visualization</div>', unsafe_allow_html=True)
                
                segment_idx = st.selectbox(
                    "Select segment to visualize:",
                    range(len(st.session_state.current_results)),
                    format_func=lambda x: f"Segment {x} ({st.session_state.current_results[x]['time_range']})"
                )
                
                if st.button("🎨 Generate Grad-CAM", use_container_width=True):
                    with st.spinner("Generating Grad-CAM visualization..."):
                        try:
                            img = st.session_state.current_images[segment_idx]
                            result = st.session_state.current_results[segment_idx]
                            
                            heatmap = generate_gradcam(st.session_state.model, img)
                            prediction_text = f"{result['class']} ({result['confidence']:.2%})"
                            
                            fig = visualize_gradcam(img, heatmap, prediction_text)
                            st.pyplot(fig)
                            
                            st.info("""
                            **Interpretation:**
                            - 🔴 Red areas: Most important for the prediction
                            - 🔵 Blue areas: Less important features
                            - The heatmap shows which frequency-time regions influenced the model's decision
                            """)
                        except Exception as e:
                            st.error(f"❌ Error generating Grad-CAM: {str(e)}")

with tab2:
    st.markdown('<div class="sub-header">Analysis History</div>', unsafe_allow_html=True)
    
    if not st.session_state.analysis_history:
        st.info("📭 No analyses yet. Upload and analyze audio files to see them here!")
    else:
        # Filters
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            filter_class = st.selectbox(
                "Filter by Classification:",
                ["All", "normal", "abnormal-pump", "abnormal-fan"]
            )
        
        with col2:
            search_filename = st.text_input("Search by filename:", "")
        
        with col3:
            if st.button("🗑️ Clear History"):
                st.session_state.analysis_history = []
                st.session_state.selected_analysis = None
                st.rerun()
        
        # Filter analyses
        filtered_analyses = st.session_state.analysis_history
        
        if filter_class != "All":
            filtered_analyses = [a for a in filtered_analyses if a['overall_class'] == filter_class]
        
        if search_filename:
            filtered_analyses = [a for a in filtered_analyses if search_filename.lower() in a['filename'].lower()]
        
        st.markdown(f"**Showing {len(filtered_analyses)} of {len(st.session_state.analysis_history)} analyses**")
        
        # Create DataFrame for table view
        if filtered_analyses:
            df_data = []
            for analysis in filtered_analyses:
                df_data.append({
                    'ID': analysis['id'],
                    'Filename': analysis['filename'],
                    'Timestamp': analysis['timestamp'],
                    'Classification': analysis['overall_class'],
                    'Segments': analysis['num_segments']
                })
            
            df = pd.DataFrame(df_data)
            
            # Display as interactive table
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Classification": st.column_config.TextColumn(
                        "Classification",
                        help="Overall classification of the audio file"
                    )
                }
            )
            
            st.markdown("---")
            st.markdown('<div class="sub-header">View Analysis Details</div>', unsafe_allow_html=True)
            
            # Select analysis to view
            selected_id = st.selectbox(
                "Select an analysis to view details:",
                [a['id'] for a in filtered_analyses],
                format_func=lambda x: f"ID {x}: {next(a['filename'] for a in filtered_analyses if a['id'] == x)}"
            )
            
            if selected_id is not None:
                selected = next(a for a in st.session_state.analysis_history if a['id'] == selected_id)
                
                # Display selected analysis
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown(f"### 📄 {selected['filename']}")
                    st.markdown(f"**Timestamp:** {selected['timestamp']}")
                    st.markdown(f"**Overall Classification:** `{selected['overall_class']}`")
                    st.markdown(f"**Total Segments:** {selected['num_segments']}")
                    
                    st.markdown("#### Segment Results:")
                    for result in selected['results']:
                        class_type = "normal" if result['class'] == "normal" else "abnormal"
                        st.markdown(f"""
                        <div class="prediction-box {class_type}">
                            <h4>Segment {result['segment']} ({result['time_range']})</h4>
                            <p style="font-size: 1.2rem; font-weight: bold;">
                                Prediction: {result['class'].upper()}
                            </p>
                            <p>Confidence: {result['confidence']:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("#### Grad-CAM Visualization")
                    
                    seg_idx = st.selectbox(
                        "Select segment:",
                        range(len(selected['results'])),
                        format_func=lambda x: f"Segment {x} ({selected['results'][x]['time_range']})",
                        key=f"gradcam_select_{selected_id}"
                    )
                    
                    if st.button("🎨 Generate Grad-CAM", key=f"gradcam_btn_{selected_id}"):
                        with st.spinner("Generating Grad-CAM..."):
                            try:
                                img = selected['images'][seg_idx]
                                result = selected['results'][seg_idx]
                                
                                heatmap = generate_gradcam(st.session_state.model, img)
                                prediction_text = f"{result['class']} ({result['confidence']:.2%})"
                                
                                fig = visualize_gradcam(img, heatmap, prediction_text)
                                st.pyplot(fig)
                            except Exception as e:
                                st.error(f"❌ Error: {str(e)}")

with tab3:
    st.markdown('<div class="sub-header">Chat Assistant</div>', unsafe_allow_html=True)
    st.markdown("Ask me anything about the app or how to interpret the results!")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                st.markdown(f"""
                <div class="chat-message user-message">
                    <b>You:</b> {msg['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <b>Assistant:</b> {msg['content']}
                </div>
                """, unsafe_allow_html=True)
    
    # Chat input
    col1, col2 = st.columns([5, 1])
    with col1:
        user_message = st.text_input("Your message:", key=f"chat_input_{len(st.session_state.chat_history)}", label_visibility="collapsed")
    with col2:
        send_button = st.button("Send", use_container_width=True)
    
    if send_button and user_message:
        # Get response
        with st.spinner("Thinking..."):
            response = chat_with_groq(user_message, st.session_state.chat_history)
            
            # Update chat history
            st.session_state.chat_history.append({"role": "user", "content": user_message})
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            
            # Rerun to update display (this will clear the input with new key)
            st.rerun()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; padding: 1rem;">
    <p><strong>Sound Guard</strong> - Audio Anomaly Detection System | Powered by ResNet50 & TensorFlow</p>
</div>
""", unsafe_allow_html=True)