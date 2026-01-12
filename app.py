import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from PIL import Image
import re

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Professional Analytics Dashboard",
    layout="wide"
)

# ================= MODERN PROFESSIONAL THEME =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global Styles */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-size: 14px;
    letter-spacing: -0.01em;
}

body {
    background: linear-gradient(135deg, #0a0e1a 0%, #1a1f2e 100%);
    color: #e2e8f0;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.1);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Headings */
h1 {
    font-weight: 700;
    font-size: 2.5rem;
    background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 50%, #2563eb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 1.5rem;
    letter-spacing: -0.02em;
}

h2 {
    font-weight: 600;
    font-size: 1.75rem;
    color: #94a3b8;
    margin-top: 2rem;
    margin-bottom: 1rem;
}

h3 {
    font-weight: 600;
    font-size: 1.25rem;
    color: #cbd5e1;
}

/* Button Styling */
.stButton > button {
    background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 100%);
    color: #ffffff;
    border: 1px solid rgba(96, 165, 250, 0.2);
    border-radius: 10px;
    padding: 0.65rem 1.5rem;
    font-size: 14px;
    font-weight: 500;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -1px rgba(0, 0, 0, 0.2);
    width: 100%;
    text-transform: none;
    letter-spacing: 0.01em;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
    border-color: rgba(96, 165, 250, 0.4);
    box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.4), 0 4px 6px -2px rgba(37, 99, 235, 0.3);
    transform: translateY(-2px);
}

.stButton > button:active {
    transform: translateY(0);
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
}

/* Sidebar Navigation Buttons */
[data-testid="stSidebar"] .stButton > button {
    background: rgba(30, 58, 138, 0.3);
    border: 1px solid rgba(96, 165, 250, 0.15);
    margin-bottom: 0.5rem;
    text-align: left;
    padding-left: 1.25rem;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(37, 99, 235, 0.4);
    border-color: rgba(96, 165, 250, 0.3);
    padding-left: 1.5rem;
}

/* Metric Cards */
.stMetric {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.8) 0%, rgba(30, 41, 59, 0.8) 100%);
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.15);
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -1px rgba(0, 0, 0, 0.2);
    transition: all 0.3s ease;
}

.stMetric:hover {
    border-color: rgba(96, 165, 250, 0.3);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.4), 0 4px 6px -2px rgba(0, 0, 0, 0.3);
    transform: translateY(-2px);
}

.stMetric label {
    color: #94a3b8 !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.stMetric [data-testid="stMetricValue"] {
    color: #60a5fa !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

/* Dataframe Styling */
.stDataFrame {
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
}

/* Tab Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background-color: transparent;
    border-bottom: 2px solid rgba(148, 163, 184, 0.1);
}

.stTabs [data-baseweb="tab"] {
    background-color: rgba(30, 41, 59, 0.5);
    border-radius: 8px 8px 0 0;
    padding: 0.75rem 1.5rem;
    color: #94a3b8;
    font-weight: 500;
    transition: all 0.3s ease;
    border: 1px solid rgba(148, 163, 184, 0.1);
    border-bottom: none;
}

.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(37, 99, 235, 0.2);
    color: #60a5fa;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.3) 0%, rgba(30, 58, 138, 0.3) 100%);
    color: #60a5fa !important;
    border-color: rgba(96, 165, 250, 0.3);
}

/* Select Box */
.stSelectbox > div > div {
    background-color: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 8px;
    color: #e2e8f0;
    transition: all 0.3s ease;
}

.stSelectbox > div > div:hover {
    border-color: rgba(96, 165, 250, 0.4);
}

/* Number Input */
.stNumberInput > div > div > input {
    background-color: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 8px;
    color: #e2e8f0;
    transition: all 0.3s ease;
}

.stNumberInput > div > div > input:focus {
    border-color: rgba(96, 165, 250, 0.5);
    box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.1);
}

/* Text Input */
.stTextInput > div > div > input {
    background-color: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 8px;
    color: #e2e8f0;
    transition: all 0.3s ease;
}

.stTextInput > div > div > input:focus {
    border-color: rgba(96, 165, 250, 0.5);
    box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.1);
}

/* File Uploader */
[data-testid="stFileUploader"] {
    background: rgba(15, 23, 42, 0.5);
    border: 2px dashed rgba(148, 163, 184, 0.3);
    border-radius: 12px;
    padding: 1.5rem;
    transition: all 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(96, 165, 250, 0.5);
    background: rgba(37, 99, 235, 0.1);
}

/* Info/Warning Box */
.stAlert {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.15) 0%, rgba(30, 58, 138, 0.15) 100%);
    border: 1px solid rgba(96, 165, 250, 0.3);
    border-radius: 10px;
    color: #93c5fd;
    padding: 1rem 1.5rem;
}

/* Divider */
hr {
    border-color: rgba(148, 163, 184, 0.15);
    margin: 2rem 0;
}

/* Markdown */
.stMarkdown a {
    color: #60a5fa;
    text-decoration: none;
    transition: color 0.2s ease;
}

.stMarkdown a:hover {
    color: #93c5fd;
}

/* Image Styling */
img {
    border-radius: 12px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.4);
}

/* Video Container */
iframe {
    border-radius: 12px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.4);
}

/* Contact Card Styling */
.contact-card {
    background: rgba(30, 41, 59, 0.5);
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.1);
    margin-bottom: 1rem;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

::-webkit-scrollbar-track {
    background: rgba(15, 23, 42, 0.5);
}

::-webkit-scrollbar-thumb {
    background: rgba(96, 165, 250, 0.3);
    border-radius: 5px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(96, 165, 250, 0.5);
}
</style>
""", unsafe_allow_html=True)

# ================= SESSION STATE INITIALIZATION =================
if "page" not in st.session_state:
    st.session_state.page = "Overview"

# ================= HELPER FUNCTIONS =================
def extract_video_id(url):
    """Extract YouTube video ID from URL"""
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([^&\n?#]+)',
        r'youtube\.com\/embed\/([^&\n?#]+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def create_plot(df, plot_type, x_col, y_col, color):
    """Create plots with consistent styling"""
    fig = None
    
    if plot_type == "scatter":
        fig = px.scatter(df, x=x_col, y=y_col, trendline="ols",
                        color_discrete_sequence=[color], template="plotly_dark")
    elif plot_type == "line":
        fig = px.line(df, x=x_col, y=y_col,
                     color_discrete_sequence=[color], template="plotly_dark")
    elif plot_type == "area":
        fig = px.area(df, x=x_col, y=y_col,
                     color_discrete_sequence=[color], template="plotly_dark")
    elif plot_type == "histogram":
        fig = px.histogram(df, x=x_col,
                          color_discrete_sequence=[color], template="plotly_dark")
    elif plot_type == "box":
        fig = px.box(df, y=y_col,
                    color_discrete_sequence=[color], template="plotly_dark")
    elif plot_type == "violin":
        fig = px.violin(df, y=y_col,
                       color_discrete_sequence=[color], template="plotly_dark")
    
    if fig:
        fig.update_layout(
            plot_bgcolor='rgba(15, 23, 42, 0.8)',
            paper_bgcolor='rgba(10, 14, 26, 0)',
            font=dict(color='#e2e8f0'),
            hovermode='closest'
        )
    
    return fig

# ================= SIDEBAR =================
st.sidebar.markdown("""
<div style="text-align: center; padding: 1rem 0 1.5rem 0;">
    <div style="font-size: 3rem; margin-bottom: 0.5rem;">📊</div>
    <div style="font-size: 1.3rem; font-weight: 700; background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; letter-spacing: 0.05em;">ANALYTICS HUB</div>
    <div style="font-size: 0.7rem; color: #64748b; margin-top: 0.25rem; font-weight: 500; letter-spacing: 0.1em;">ENTERPRISE EDITION</div>
</div>
""", unsafe_allow_html=True)

pages = ["Overview", "Visualizations", "Statistics", "Forecasting", "Tutorial", "Contact"]
for p in pages:
    if st.sidebar.button(p):
        st.session_state.page = p

st.sidebar.markdown("---")

# ================= OVERVIEW PAGE =================
if st.session_state.page == "Overview":
    st.title("Professional Analytics Dashboard")
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(37, 99, 235, 0.15) 0%, rgba(30, 58, 138, 0.15) 100%); 
                border: 1px solid rgba(96, 165, 250, 0.3); 
                border-radius: 12px; 
                padding: 1.5rem; 
                margin-bottom: 2rem;
                text-align: center;">
        <h3 style="color: #60a5fa; margin: 0 0 0.5rem 0;">Welcome to Analytics Hub</h3>
        <p style="color: #94a3b8; margin: 0;">Upload your CSV file below to unlock powerful insights and visualizations</p>
    </div>
    """, unsafe_allow_html=True)
    
    # File uploader on main page
    uploaded_file = st.file_uploader("📁 Upload Your CSV Dataset", type=["csv"], help="Select a CSV file to begin analysis")

    # FIXED LOGIC: Store in session state so data persists across pages
    if uploaded_file:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.success("✅ Dataset loaded successfully!")

    if "df" in st.session_state:
        df = st.session_state.df
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", f"{df.shape[0]:,}")
        c2.metric("Columns", df.shape[1])
        c3.metric("Numeric Fields", df.select_dtypes(np.number).shape[1])
        c4.metric("Text Fields", df.shape[1] - df.select_dtypes(np.number).shape[1])

        st.subheader("Dataset Preview")
        st.dataframe(df, use_container_width=True)
    else:
        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem; color: #64748b;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">📊</div>
            <h3 style="color: #94a3b8;">No Data Uploaded Yet</h3>
            <p>Upload a CSV file above to start exploring your data with advanced analytics tools</p>
        </div>
        """, unsafe_allow_html=True)

# ================= VISUALIZATIONS PAGE =================
elif st.session_state.page == "Visualizations":
    st.title("Data Visualizations")
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please upload a dataset from the Overview page first.")
        if st.button("Go to Overview"):
            st.session_state.page = "Overview"
            st.rerun()
    else:
        df_full = st.session_state.df
        all_cols = df_full.columns.tolist()
        
        # ================= GLOBAL FILTER SECTION =================
        st.markdown("### 🛠️ Data Intelligence & Filtering")
        
        with st.expander("🔎 Filter & Sort Data (Applies to all charts)", expanded=False):
            st.info("Use these options to focus on specific segments of your data (e.g., Top 200 items, Sort by Sales).")
            
            f_col1, f_col2, f_col3 = st.columns([1, 1, 2])
            
            with f_col1:
                sort_column = st.selectbox("Sort By (Optional)", ["None"] + all_cols)
            
            with f_col2:
                sort_order = st.radio("Order", ["Descending", "Ascending"], horizontal=True)
            
            with f_col3:
                max_val = len(df_full)
                # If dataset is huge, default to 500 or full if smaller
                default_val = min(500, max_val)
                row_limit = st.slider("Number of Rows to Display (Top N)", 
                                    min_value=5, 
                                    max_value=max_val, 
                                    value=max_val,
                                    help="Slide to reduce data size. Example: Select 200 to see only the top 200 rows.")
        
        # Apply Filtering Logic
        df = df_full.copy()
        
        # 1. Sort
        if sort_column != "None":
            is_asc = True if sort_order == "Ascending" else False
            df = df.sort_values(by=sort_column, ascending=is_asc)
            
        # 2. Slice (Top N)
        df = df.head(row_limit)
        
        st.markdown(f"**Showing: {len(df)} rows** out of {len(df_full)}")
        st.markdown("---")
        # ========================================================

        numeric_cols = df.select_dtypes(np.number).columns.tolist()
        
        # Color palette
        color_map = {
            "Blue": "#3b82f6",
            "Cyan": "#06b6d4",
            "Purple": "#a855f7",
            "Emerald": "#10b981",
            "Orange": "#f97316",
            "Pink": "#ec4899",
            "Red": "#ef4444",
            "Yellow": "#eab308"
        }
        
        if len(df) == 0:
            st.error("⚠️ Filter resulted in 0 rows. Please adjust your filters.")
        else:
            tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
                "📈 Scatter", "📊 Histogram", "📦 Box Plot", "📉 Line Chart", 
                "🌊 Area Chart", "🔗 Correlation", "🎻 Violin", "📍 CPI Chart"
            ])
            
            # SCATTER PLOT
            with tab1:
                st.subheader("Scatter Plot Analysis")
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    x_scatter = st.selectbox("X-axis", numeric_cols, key="scatter_x")
                with col2:
                    y_scatter = st.selectbox("Y-axis", numeric_cols, key="scatter_y", 
                                            index=min(1, len(numeric_cols)-1))
                with col3:
                    color_scatter = st.selectbox("Color", list(color_map.keys()), key="color_scatter")
                
                if st.button("Generate Scatter Plot", key="btn_scatter"):
                    fig = create_plot(df, "scatter", x_scatter, y_scatter, color_map[color_scatter])
                    st.plotly_chart(fig, use_container_width=True)
            
            # HISTOGRAM
            with tab2:
                st.subheader("Distribution Analysis")
                col1, col2 = st.columns([3, 1])
                with col1:
                    x_hist = st.selectbox("Select Column", numeric_cols, key="hist_col")
                with col2:
                    color_hist = st.selectbox("Color", list(color_map.keys()), key="color_hist")
                
                if st.button("Generate Histogram", key="btn_hist"):
                    fig = create_plot(df, "histogram", x_hist, None, color_map[color_hist])
                    st.plotly_chart(fig, use_container_width=True)
            
            # BOX PLOT
            with tab3:
                st.subheader("Box Plot Analysis")
                col1, col2 = st.columns([3, 1])
                with col1:
                    y_box = st.selectbox("Select Column", numeric_cols, key="box_col")
                with col2:
                    color_box = st.selectbox("Color", list(color_map.keys()), key="color_box")
                
                if st.button("Generate Box Plot", key="btn_box"):
                    fig = create_plot(df, "box", None, y_box, color_map[color_box])
                    st.plotly_chart(fig, use_container_width=True)
            
            # LINE CHART
            with tab4:
                st.subheader("Line Chart Analysis")
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    x_line = st.selectbox("X-axis", all_cols, key="line_x")
                with col2:
                    y_line = st.selectbox("Y-axis", numeric_cols, key="line_y")
                with col3:
                    color_line = st.selectbox("Color", list(color_map.keys()), key="color_line")
                
                if st.button("Generate Line Chart", key="btn_line"):
                    fig = create_plot(df, "line", x_line, y_line, color_map[color_line])
                    st.plotly_chart(fig, use_container_width=True)
            
            # AREA CHART
            with tab5:
                st.subheader("Area Chart Analysis")
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    x_area = st.selectbox("X-axis", all_cols, key="area_x")
                with col2:
                    y_area = st.selectbox("Y-axis", numeric_cols, key="area_y")
                with col3:
                    color_area = st.selectbox("Color", list(color_map.keys()), key="color_area")
                
                if st.button("Generate Area Chart", key="btn_area"):
                    fig = create_plot(df, "area", x_area, y_area, color_map[color_area])
                    st.plotly_chart(fig, use_container_width=True)
            
            # CORRELATION MATRIX
            with tab6:
                st.subheader("Correlation Matrix")
                if st.button("Generate Correlation Matrix", key="btn_corr"):
                    corr = df.select_dtypes(np.number).corr()
                    fig = px.imshow(
                        corr, 
                        text_auto=".2f", 
                        color_continuous_scale="RdBu_r",
                        template="plotly_dark",
                        aspect="auto"
                    )
                    fig.update_layout(
                        plot_bgcolor='rgba(15, 23, 42, 0.8)',
                        paper_bgcolor='rgba(10, 14, 26, 0)',
                        font=dict(color='#e2e8f0')
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # VIOLIN PLOT
            with tab7:
                st.subheader("Violin Plot Analysis")
                col1, col2 = st.columns([3, 1])
                with col1:
                    y_violin = st.selectbox("Select Column", numeric_cols, key="violin_col")
                with col2:
                    color_violin = st.selectbox("Color", list(color_map.keys()), key="color_violin")
                
                if st.button("Generate Violin Plot", key="btn_violin"):
                    fig = create_plot(df, "violin", None, y_violin, color_map[color_violin])
                    st.plotly_chart(fig, use_container_width=True)
            
            # CPI CHART (Consumer Price Index / Custom Plot)
            with tab8:
                st.subheader("CPI Chart (Cumulative Performance Index)")
                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    x_cpi = st.selectbox("X-axis (Time/Index)", all_cols, key="cpi_x")
                with col2:
                    y_cpi = st.selectbox("Y-axis (Value)", numeric_cols, key="cpi_y")
                with col3:
                    color_cpi = st.selectbox("Color", list(color_map.keys()), key="color_cpi")
                
                if st.button("Generate CPI Chart", key="btn_cpi"):
                    # Calculate cumulative index (normalized to 100 at start)
                    # Note: Using the filtered df here
                    df_sorted = df.sort_values(x_cpi)
                    values = df_sorted[y_cpi].values
                    cpi = (values / values[0]) * 100 if values[0] != 0 else values
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df_sorted[x_cpi],
                        y=cpi,
                        mode='lines+markers',
                        name='CPI',
                        line=dict(color=color_map[color_cpi], width=3),
                        marker=dict(size=6)
                    ))
                    fig.add_hline(y=100, line_dash="dash", line_color="#94a3b8", 
                                annotation_text="Base Index (100)")
                    fig.update_layout(
                        template="plotly_dark",
                        plot_bgcolor='rgba(15, 23, 42, 0.8)',
                        paper_bgcolor='rgba(10, 14, 26, 0)',
                        font=dict(color='#e2e8f0'),
                        hovermode='x unified',
                        yaxis_title="Index (Base = 100)",
                        xaxis_title=x_cpi
                    )
                    st.plotly_chart(fig, use_container_width=True)

# ================= STATISTICS PAGE =================
elif st.session_state.page == "Statistics":
    st.title("Descriptive Statistics")
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please upload a dataset from the Overview page first.")
        if st.button("Go to Overview"):
            st.session_state.page = "Overview"
            st.rerun()
    else:
        df = st.session_state.df
        
        # Adding simple filter for statistics too
        with st.expander("🔎 Filter Statistics Data", expanded=False):
             row_limit = st.slider("Analyze top N rows:", 5, len(df), len(df))
             df_stats = df.head(row_limit)
        
        tab1, tab2 = st.tabs(["📋 Summary Statistics", "🔗 Correlation Matrix"])

        with tab1:
            st.subheader(f"Descriptive Statistics Summary (First {row_limit} rows)")
            stats = df_stats.select_dtypes(np.number).describe().T
            st.dataframe(stats, use_container_width=True)
            
            st.subheader("Data Types")
            dtype_df = pd.DataFrame({
                'Column': df_stats.columns,
                'Data Type': df_stats.dtypes.values,
                'Non-Null Count': df_stats.count().values,
                'Null Count': df_stats.isnull().sum().values
            })
            st.dataframe(dtype_df, use_container_width=True)

        with tab2:
            st.subheader("Correlation Analysis")
            corr = df_stats.select_dtypes(np.number).corr()
            fig = px.imshow(
                corr, 
                text_auto=".2f", 
                color_continuous_scale="RdBu_r",
                template="plotly_dark",
                aspect="auto"
            )
            fig.update_layout(
                plot_bgcolor='rgba(15, 23, 42, 0.8)',
                paper_bgcolor='rgba(10, 14, 26, 0)',
                font=dict(color='#e2e8f0')
            )
            st.plotly_chart(fig, use_container_width=True)

# ================= FORECASTING PAGE =================
elif st.session_state.page == "Forecasting":
    st.title("Time Series Forecasting")
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please upload a dataset from the Overview page first.")
        if st.button("Go to Overview"):
            st.session_state.page = "Overview"
            st.rerun()
    else:
        df = st.session_state.df
        numeric_cols = df.select_dtypes(np.number).columns.tolist()
        
        st.markdown("""
        <div style="background: rgba(37, 99, 235, 0.1); border-left: 4px solid #3b82f6; 
                    padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem;">
            <strong>Note:</strong> Select a forecasting method and configure parameters below. 
            ARIMA works best with time-series data, ETS handles trends and seasonality.
        </div>
        """, unsafe_allow_html=True)
        
        # Model Selection
        col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
        with col1:
            forecast_col = st.selectbox("Select Column to Forecast", numeric_cols)
        with col2:
            forecast_method = st.selectbox("Forecasting Method", 
                                          ["ARIMA", "ETS", "Naive"])
        with col3:
            horizon = st.number_input("Forecast Steps", min_value=1, max_value=100, value=12)
        with col4:
            color_forecast = st.selectbox("Forecast Color", 
                                         ["Blue", "Cyan", "Purple", "Emerald", "Orange"])
        
        # Filter for Forecast specifically
        st.write("")
        with st.expander("⚙️ Forecasting Data Range", expanded=True):
            st.info("Limit training data to the most recent observations for better short-term accuracy.")
            data_limit = st.slider("Use Last N Rows for Training:", 
                                  min_value=10, 
                                  max_value=len(df), 
                                  value=min(200, len(df)))
        
        color_map = {
            "Blue": "#3b82f6", "Cyan": "#06b6d4", "Purple": "#a855f7",
            "Emerald": "#10b981", "Orange": "#f97316"
        }

        if st.button("🚀 Run Forecast Model", key="btn_forecast"):
            try:
                with st.spinner(f"Training {forecast_method} model... This may take a moment."):
                    # Prepare data (Taking the last N rows based on slider)
                    series = df[forecast_col].tail(data_limit).dropna().reset_index(drop=True)
                    
                    if len(series) < 3:
                        st.error("❌ Not enough data points. Need at least 3 observations.")
                    else:
                        forecast = None
                        
                        # ARIMA Method
                        if forecast_method == "ARIMA":
                            try:
                                from statsmodels.tsa.arima.model import ARIMA
                                model = ARIMA(series, order=(1, 1, 1))
                                fit = model.fit()
                                forecast = fit.forecast(steps=int(horizon))
                                
                                with st.expander("📊 ARIMA Model Summary"):
                                    st.text(fit.summary())
                                    
                            except Exception as e:
                                st.error(f"❌ ARIMA failed: {str(e)}")
                                st.info("💡 Try using Naive or ETS method, or ensure data has enough variation.")
                        
                        # ETS Method (Exponential Smoothing)
                        elif forecast_method == "ETS":
                            try:
                                from statsmodels.tsa.holtwinters import ExponentialSmoothing
                                # Simple exponential smoothing
                                model = ExponentialSmoothing(series, trend='add', seasonal=None)
                                fit = model.fit()
                                forecast = fit.forecast(steps=int(horizon))
                                
                                st.info("📈 Using Exponential Smoothing (ETS) with additive trend")
                                
                            except Exception as e:
                                st.error(f"❌ ETS failed: {str(e)}")
                                st.info("💡 Trying simple exponential smoothing...")
                                try:
                                    from statsmodels.tsa.holtwinters import SimpleExpSmoothing
                                    model = SimpleExpSmoothing(series)
                                    fit = model.fit()
                                    forecast = fit.forecast(steps=int(horizon))
                                except:
                                    st.error("❌ Simple smoothing also failed. Try Naive method.")
                        
                        # Naive Method
                        elif forecast_method == "Naive":
                            # Naive forecast: last value repeated
                            last_value = series.iloc[-1]
                            forecast = pd.Series([last_value] * int(horizon))
                            st.info("📊 Using Naive forecast (last observed value repeated)")
                        
                        # Create visualization if forecast succeeded
                        if forecast is not None and len(forecast) > 0:
                            fig = go.Figure()
                            
                            # Historical data
                            fig.add_trace(go.Scatter(
                                x=list(range(len(series))),
                                y=series.values,
                                name="Historical Data", 
                                line=dict(color="#94a3b8", width=2),
                                mode='lines'
                            ))
                            
                            # Forecast data
                            forecast_x = list(range(len(series), len(series) + int(horizon)))
                            forecast_values = forecast.values if hasattr(forecast, 'values') else forecast
                            
                            fig.add_trace(go.Scatter(
                                x=forecast_x,
                                y=forecast_values,
                                name=f"{forecast_method} Forecast",
                                line=dict(color=color_map[color_forecast], width=3, dash='dash'),
                                mode='lines+markers',
                                marker=dict(size=6)
                            ))
                            
                            # Add shaded region for forecast
                            fig.add_vrect(
                                x0=len(series)-0.5, x1=len(series) + int(horizon),
                                fillcolor=color_map[color_forecast], opacity=0.1,
                                layer="below", line_width=0,
                            )
                            
                            fig.update_layout(
                                template="plotly_dark",
                                plot_bgcolor='rgba(15, 23, 42, 0.8)',
                                paper_bgcolor='rgba(10, 14, 26, 0)',
                                font=dict(color='#e2e8f0'),
                                hovermode='x unified',
                                xaxis_title="Time Index (Training Window)",
                                yaxis_title=forecast_col,
                                showlegend=True
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Display forecast values
                            st.subheader(f"{forecast_method} Forecast Values")
                            forecast_df = pd.DataFrame({
                                'Step': range(1, int(horizon) + 1),
                                'Forecasted Value': forecast_values
                            })
                            st.dataframe(forecast_df, use_container_width=True)
                            
                            # Download forecast
                            csv = forecast_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Forecast as CSV",
                                data=csv,
                                file_name=f"{forecast_method}_forecast.csv",
                                mime="text/csv"
                            )
                        else:
                            st.error("❌ Forecast generation failed. Please try a different method.")
                            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("💡 Please ensure your data is suitable for time series forecasting.")

# ================= TUTORIAL PAGE =================
elif st.session_state.page == "Tutorial":
    st.title("📺 Video Tutorial")
    
    # Simple Video Display Only
    video_id = "PWeLCDqD3Gk"  # Replace with actual ID
    
    st.markdown(f"""
    <div style="position: relative; padding-bottom: 56.25%; height: 0; overflow: hidden; border-radius: 12px; 
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.4); margin-bottom: 2rem;">
        <iframe 
            style="position: absolute; top: 0; left: 0; width: 100%; height: 100%;" 
            src="https://www.youtube.com/embed/{video_id}" 
            frameborder="0" 
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
            allowfullscreen>
        </iframe>
    </div>
    """, unsafe_allow_html=True)

# ================= CONTACT PAGE =================
elif st.session_state.page == "Contact":
    st.title("📬 Professional Profile & Contact")
    
    # Layout: Sidebar Profile (Left) and Details (Right)
    col_profile, col_details = st.columns([1, 2])

    # Left Column: Profile Card
    with col_profile:
        st.markdown('<div class="contact-card">', unsafe_allow_html=True)
        try:
            image = Image.open("profile.jpeg")
            st.image(image, use_container_width=True)
        except Exception as e:
            # Fallback if image not found
            st.markdown("""
            <div style="width: 100%; height: 250px; background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); 
                        border-radius: 12px; display: flex; align-items: center; justify-content: center; 
                        font-size: 5rem; color: white; margin-bottom: 1rem;">
                👤
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <h3 style="text-align: center; color: white; margin-bottom: 0;">Omer Imran Khan</h3>
        <p style="text-align: center; color: #60a5fa; font-weight: 500;">Aspiring Data Scientist</p>
        <hr style="margin: 1rem 0; border-color: rgba(255,255,255,0.1);">
        
        <div style="margin-bottom: 0.8rem;">
            <span style="font-size: 1.2rem;">📍</span> <span style="color: #cbd5e1; margin-left: 10px;">Lahore, Pakistan</span>
        </div>
        <div style="margin-bottom: 0.8rem;">
            <span style="font-size: 1.2rem;">📧</span> <span style="color: #cbd5e1; margin-left: 10px;">omerimrankhan245@gmail.com</span>
        </div>
        <div style="margin-bottom: 0.8rem;">
            <span style="font-size: 1.2rem;">📞</span> <span style="color: #cbd5e1; margin-left: 10px;">0331-2668899</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Download Resume Button (Placeholder functionality)
        st.download_button(
            label="📄 Download Curriculum Vitae",
            data="Placeholder for Resume PDF",
            file_name="Resume_Omer_Imran_Khan.pdf",
            mime="application/pdf",
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # Right Column: Detailed Tabs
    with col_details:
        tab1, tab2, tab3, tab4 = st.tabs(["👨‍💻 About Me", "🎓 Education", "🛠️ Technical Skills", "🎯 Interests"])

        with tab1:
            st.markdown("""
            ### Professional Summary
            Data science enthusiast with a robust foundation in statistics and a passion for uncovering actionable insights from complex datasets. 
            Highly skilled in transforming raw data into interactive dashboards and visual narratives using Python and modern web technologies.
            
            Dedicated to leveraging statistical modeling and machine learning to solve real-world problems. My approach combines rigorous analytical methods with intuitive design to make data accessible to all stakeholders.
            """)
            
            st.info("💡 Open to opportunities in Data Analysis, Machine Learning, and Business Intelligence.")

        with tab2:
            st.markdown("""
            ### Academic Background
            
            **Bachelor of Science in Statistics (BS Statistics)** *Focus on Applied Statistics, Probability Theory, and Data Analysis*
            
            ---
            
            ### Key Coursework
            * Statistical Inference & Hypothesis Testing
            * Regression Analysis & Time Series Forecasting
            * Probability Distributions
            * Experimental Design
            * Computational Statistics
            """)

        with tab3:
            st.markdown("### Technical Expertise")
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("""
                **Programming & Scripting**
                * Python (Pandas, NumPy, Scikit-learn)
                * R Language
                * SQL
                
                **Data Visualization**
                * Plotly / Dash
                * Streamlit
                * Matplotlib & Seaborn
                * Tableau
                """)
            
            with c2:
                st.markdown("""
                **Analysis & Modeling**
                * Time Series Analysis (ARIMA, SARIMA)
                * Predictive Modeling
                * Exploratory Data Analysis (EDA)
                * Statistical Testing
                
                **Tools**
                * Jupyter Notebooks
                * VS Code
                * Git / GitHub
                """)

        with tab4:
            st.markdown("""
            ### Personal Interests & Hobbies
            
            **🏏 Sports** Active participation in team sports which fosters discipline and collaboration.
            * Cricket
            * Badminton
            * Table Tennis
            
            **🧠 Professional Interests**
            * **Deep Learning:** Exploring neural networks for pattern recognition.
            * **Dashboard Design:** Creating user-centric UI/UX for data apps.
            * **Predictive Analytics:** Forecasting trends to aid decision-making.
            """)