import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import io
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
import reportlab.lib.pagesizes as pagesizes
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import matplotlib.pyplot as plt
import seaborn as sns

# Load environment variables
load_dotenv()

# Check API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("❌ Please set the GROQ_API_KEY environment variable.")
    st.stop()

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

# ------------------ UTILS ------------------ #

def get_spreadsheet_data(uploaded_files):
    """Read spreadsheet data (CSV or Excel)"""
    dataframes = {}
    for file in uploaded_files:
        try:
            if file.name.endswith('.csv'):
                df = pd.read_csv(file)
                dataframes[file.name] = df
            elif file.name.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file)
                dataframes[file.name] = df
        except Exception as e:
            st.error(f"Error reading {file.name}: {e}")
    return dataframes

def query_groq(prompt):
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_completion_tokens=1024,
        top_p=1,
        stream=False,
    )
    return completion.choices[0].message.content

# ------------------ SPREADSHEET ANALYSIS FUNCTIONS ------------------ #

def calculate_descriptive_stats(df):
    """Calculate descriptive statistics for numerical columns"""
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    stats = {}
    
    for col in numerical_cols:
        stats[col] = {
            'mean': df[col].mean(),
            'median': df[col].median(),
            'min': df[col].min(),
            'max': df[col].max(),
            'std': df[col].std(),
            'count': df[col].count(),
            'missing': df[col].isnull().sum(),
            'missing_percentage': (df[col].isnull().sum() / len(df)) * 100
        }
    
    return stats

def detect_anomalies(df):
    """Detect anomalies using IQR method"""
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    anomalies = {}
    
    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        anomalies[col] = {
            'count': len(outliers),
            'percentage': (len(outliers) / len(df)) * 100,
            'outliers': outliers[col].tolist() if len(outliers) > 0 else []
        }
    
    return anomalies

def analyze_categorical_data(df):
    """Analyze categorical columns"""
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_analysis = {}
    
    for col in categorical_cols:
        value_counts = df[col].value_counts()
        percentages = (value_counts / len(df)) * 100
        
        categorical_analysis[col] = {
            'unique_count': df[col].nunique(),
            'value_counts': value_counts.to_dict(),
            'percentages': percentages.to_dict(),
            'missing': df[col].isnull().sum(),
            'missing_percentage': (df[col].isnull().sum() / len(df)) * 100
        }
    
    return categorical_analysis

def generate_ai_summary(df, stats, anomalies, categorical_analysis):
    """Generate AI-powered summary of the data"""
    data_info = f"""
    Dataset Overview:
    - Shape: {df.shape}
    - Columns: {list(df.columns)}
    - Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
    
    Key Statistics:
    {stats}
    
    Anomalies:
    {anomalies}
    
    Categorical Analysis:
    {categorical_analysis}
    """
    
    prompt = f"""
    Analyze this dataset and provide a comprehensive summary with key insights.
    Focus on:
    1. Overall data quality and completeness
    2. Key trends and patterns in numerical data
    3. Distribution of categorical data
    4. Potential data quality issues
    5. Interesting observations
    
    Data Information:
    {data_info}
    
    Provide a structured, professional summary:
    """
    
    return query_groq(prompt)

def filter_data(df, filters):
    """Apply filters to dataframe"""
    filtered_df = df.copy()
    
    for column, condition in filters.items():
        if condition['type'] == 'range':
            if condition['min'] is not None:
                filtered_df = filtered_df[filtered_df[column] >= condition['min']]
            if condition['max'] is not None:
                filtered_df = filtered_df[filtered_df[column] <= condition['max']]
        elif condition['type'] == 'categorical':
            if condition['values']:
                filtered_df = filtered_df[filtered_df[column].isin(condition['values'])]
        elif condition['type'] == 'text':
            if condition['value']:
                filtered_df = filtered_df[filtered_df[column].astype(str).str.contains(condition['value'], case=False)]
    
    return filtered_df

def export_to_pdf(summary, stats, filename="report.pdf"):
    """Export analysis to PDF"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=pagesizes.A4)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
        textColor=colors.darkblue
    )
    story.append(Paragraph("Data Analysis Report", title_style))
    
    # Summary
    story.append(Paragraph("Summary", styles['Heading2']))
    story.append(Paragraph(summary, styles['BodyText']))
    story.append(Spacer(1, 12))
    
    # Statistics
    story.append(Paragraph("Descriptive Statistics", styles['Heading2']))
    stats_data = [["Column", "Mean", "Median", "Min", "Max", "Std"]]
    for col, values in stats.items():
        stats_data.append([
            col,
            f"{values['mean']:.2f}",
            f"{values['median']:.2f}",
            f"{values['min']:.2f}",
            f"{values['max']:.2f}",
            f"{values['std']:.2f}"
        ])
    
    stats_table = Table(stats_data)
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(stats_table)
    
    doc.build(story)
    buffer.seek(0)
    return buffer

def compare_dataframes(df1, df2, key_column):
    """Compare two dataframes on a key column"""
    common_cols = set(df1.columns) & set(df2.columns)
    comparison = {}
    
    for col in common_cols:
        if col != key_column and pd.api.types.is_numeric_dtype(df1[col]) and pd.api.types.is_numeric_dtype(df2[col]):
            comparison[col] = {
                'df1_mean': df1[col].mean(),
                'df2_mean': df2[col].mean(),
                'difference': df2[col].mean() - df1[col].mean(),
                'percentage_change': ((df2[col].mean() - df1[col].mean()) / df1[col].mean() * 100) if df1[col].mean() != 0 else 0
            }
    
    return comparison

def detect_trends(df, date_column=None):
    """Detect trends and patterns in data"""
    trends = {}
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        # Simple trend detection (increasing/decreasing)
        if len(df) > 1:
            first_val = df[col].iloc[0]
            last_val = df[col].iloc[-1]
            trend = "increasing" if last_val > first_val else "decreasing" if last_val < first_val else "stable"
            trends[col] = {
                'trend': trend,
                'change': last_val - first_val,
                'percentage_change': ((last_val - first_val) / first_val * 100) if first_val != 0 else 0
            }
    
    return trends

# ------------------ CHATBOT FUNCTIONS ------------------ #

def create_data_context(filename, df, analysis_results):
    """Create context about the data for the chatbot"""
    analysis = analysis_results.get(filename, {})
    
    context = f"""
    DATASET: {filename}
    SHAPE: {df.shape[0]} rows, {df.shape[1]} columns
    COLUMNS: {list(df.columns)}
    
    DATA SAMPLE (first 5 rows):
    {df.head().to_string()}
    
    COLUMN INFORMATION:
    """
    
    # Add column details
    for col in df.columns:
        dtype = df[col].dtype
        null_count = df[col].isnull().sum()
        unique_count = df[col].nunique()
        context += f"\n- {col}: {dtype}, {null_count} nulls, {unique_count} unique values"
    
    # Add statistical context
    if 'stats' in analysis:
        context += "\n\nSTATISTICAL SUMMARY:"
        for col, stats in analysis['stats'].items():
            context += f"\n- {col}: mean={stats['mean']:.2f}, min={stats['min']:.2f}, max={stats['max']:.2f}"
    
    # Add categorical context
    if 'categorical' in analysis:
        context += "\n\nCATEGORICAL DISTRIBUTIONS:"
        for col, cat_info in analysis['categorical'].items():
            top_categories = list(cat_info['value_counts'].keys())[:3]
            context += f"\n- {col}: top values = {top_categories}"
    
    return context

def create_chatbot_prompt(user_question, data_context, conversation_history):
    """Create prompt for the spreadsheet-specific chatbot"""
    
    history_text = ""
    for msg in conversation_history[-6:]:  # Keep last 6 messages for context
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"
    
    prompt = f"""
    You are a specialized data analysis assistant. Your role is to help users understand and analyze their spreadsheet data.

    DATA CONTEXT:
    {data_context}

    CONVERSATION HISTORY:
    {history_text}

    CURRENT QUESTION:
    {user_question}

    INSTRUCTIONS:
    1. Answer based ONLY on the data context provided above
    2. If the question cannot be answered with the available data, explain what's missing
    3. Be specific and reference actual columns, values, and patterns from the data
    4. Provide numerical answers when possible
    5. Suggest relevant analyses or visualizations
    6. If asked about trends, patterns, or insights, use the statistical information provided

    ANSWER:
    """
    
    return prompt

def query_data_specific_question(prompt):
    """Query Groq with data-specific questions"""
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,  # Lower temperature for more factual responses
        max_completion_tokens=1024,
        top_p=1,
        stream=False,
    )
    return completion.choices[0].message.content

# ------------------ UI ------------------ #

def main():
    st.set_page_config(page_title="AI Spreadsheet Analysis Assistant", page_icon="🧠", layout="wide")

    st.markdown(
        """
        <style>
        .big-title {
            font-size: 36px;
            font-weight: bold;
            color: #2c3e50;
        }
        .sidebar .sidebar-content {
            background-color: #f0f2f6;
        }
        .chat-bubble-user {
            background-color: #3498db;
            color: white;
            padding: 12px;
            border-radius: 15px;
            margin-bottom: 10px;
            max-width: 80%;
            margin-left: auto;
        }
        .chat-bubble-assistant {
            background-color: #f1f3f4;
            color: #2c3e50;
            padding: 12px;
            border-radius: 15px;
            margin-bottom: 10px;
            max-width: 80%;
            margin-right: auto;
            border: 1px solid #e0e0e0;
        }
        .chat-container {
            height: 500px;
            overflow-y: auto;
            padding: 10px;
            border: 1px solid #e0e0e0;
            border-radius: 10px;
            margin-bottom: 20px;
            background-color: #fafafa;
        }
        .suggested-question {
            background-color: #e3f2fd;
            border: 1px solid #90caf9;
            border-radius: 20px;
            padding: 8px 16px;
            margin: 5px;
            cursor: pointer;
            display: inline-block;
            font-size: 14px;
        }
        .suggested-question:hover {
            background-color: #bbdefb;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="big-title">📊 AI Spreadsheet Analysis Assistant</div>', unsafe_allow_html=True)
    st.write("Analyze your spreadsheet data with advanced AI capabilities")

    with st.sidebar:
        st.header("📁 Upload Spreadsheets")
        
        uploaded_files = st.file_uploader("Upload CSV or Excel files", 
                                        accept_multiple_files=True, 
                                        type=["csv", "xlsx", "xls"])
        
        process_files = st.button("🚀 Process Files")
        
        # Analysis options
        if uploaded_files:
            st.header("⚙️ Analysis Options")
            analysis_type = st.selectbox("Analysis Type", 
                                       ["Basic Analysis", "Advanced Insights", "Comparison"])
            
            if analysis_type == "Comparison" and len(uploaded_files) >= 2:
                st.subheader("Comparison Settings")
                # Get column options from first file
                first_file_data = get_spreadsheet_data([uploaded_files[0]])
                if first_file_data:
                    first_df = list(first_file_data.values())[0]
                    compare_key = st.selectbox("Key column for comparison", 
                                             options=list(first_df.columns))

    # Initialize session state
    if "dataframes" not in st.session_state:
        st.session_state["dataframes"] = {}

    if "analysis_results" not in st.session_state:
        st.session_state["analysis_results"] = {}

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = {}

    if "current_file" not in st.session_state:
        st.session_state["current_file"] = None

    # ----------------- MAIN CONTENT -----------------
    if uploaded_files and process_files:
        with st.spinner("🔍 Analyzing spreadsheet data..."):
            dataframes = get_spreadsheet_data(uploaded_files)
            st.session_state["dataframes"] = dataframes
            
            # Initialize chat history for each file
            for filename in dataframes.keys():
                if filename not in st.session_state["chat_history"]:
                    st.session_state["chat_history"][filename] = []
            
            # Analyze each dataframe
            for filename, df in dataframes.items():
                analysis = {}
                
                # Basic info
                analysis['shape'] = df.shape
                analysis['columns'] = list(df.columns)
                analysis['dtypes'] = df.dtypes.to_dict()
                
                # Descriptive statistics
                analysis['stats'] = calculate_descriptive_stats(df)
                
                # Anomaly detection
                analysis['anomalies'] = detect_anomalies(df)
                
                # Categorical analysis
                analysis['categorical'] = analyze_categorical_data(df)
                
                # Trends
                analysis['trends'] = detect_trends(df)
                
                # AI Summary
                analysis['ai_summary'] = generate_ai_summary(df, analysis['stats'], 
                                                           analysis['anomalies'], 
                                                           analysis['categorical'])
                
                st.session_state["analysis_results"][filename] = analysis
            
            st.success(f"✅ Processed {len(dataframes)} spreadsheet(s)")

    # Display results
    if st.session_state["dataframes"]:
        # Spreadsheet Analysis Interface - Added Chatbot tab
        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
            "📊 Overview", "🔍 Analysis", "📈 Insights", "🔎 Filter", "📤 Export", "🔄 Compare", "💬 Chat with Data"
        ])
        
        with tab1:  # Overview
            for filename, df in st.session_state["dataframes"].items():
                st.subheader(f"📁 {filename}")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Rows", df.shape[0])
                with col2:
                    st.metric("Columns", df.shape[1])
                with col3:
                    st.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
                with col4:
                    missing_total = df.isnull().sum().sum()
                    st.metric("Missing Values", missing_total)
                
                st.dataframe(df.head(10), use_container_width=True)
                
                # Column information
                st.subheader("Column Information")
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Data Type': df.dtypes,
                    'Non-Null Count': df.count(),
                    'Null Count': df.isnull().sum(),
                    'Unique Values': [df[col].nunique() for col in df.columns]
                })
                st.dataframe(col_info, use_container_width=True)
        
        with tab2:  # Analysis
            for filename, analysis in st.session_state["analysis_results"].items():
                st.subheader(f"📈 Analysis: {filename}")
                
                # Descriptive Statistics
                st.write("### Descriptive Statistics")
                stats_df = pd.DataFrame(analysis['stats']).T
                st.dataframe(stats_df, use_container_width=True)
                
                # Anomalies
                st.write("### Anomaly Detection")
                anomalies_df = pd.DataFrame(analysis['anomalies']).T
                if not anomalies_df.empty:
                    st.dataframe(anomalies_df, use_container_width=True)
                else:
                    st.info("No significant anomalies detected")
                
                # Categorical Analysis
                st.write("### Categorical Data Analysis")
                for col, cat_analysis in analysis['categorical'].items():
                    with st.expander(f"Column: {col}"):
                        st.write(f"Unique values: {cat_analysis['unique_count']}")
                        st.write(f"Missing values: {cat_analysis['missing']} ({cat_analysis['missing_percentage']:.2f}%)")
                        
                        # Display value counts
                        value_counts_df = pd.DataFrame({
                            'Value': list(cat_analysis['value_counts'].keys()),
                            'Count': list(cat_analysis['value_counts'].values()),
                            'Percentage': list(cat_analysis['percentages'].values())
                        })
                        st.dataframe(value_counts_df, use_container_width=True)
        
        with tab3:  # Insights
            for filename, analysis in st.session_state["analysis_results"].items():
                st.subheader(f"🤖 AI Insights: {filename}")
                st.write(analysis['ai_summary'])
                
                # Trends
                st.write("### Trend Analysis")
                trends_df = pd.DataFrame(analysis['trends']).T
                if not trends_df.empty:
                    st.dataframe(trends_df, use_container_width=True)
                    
                    # Simple visualization
                    st.write("### Data Visualization")
                    numerical_cols = list(trends_df.index)
                    if numerical_cols:
                        selected_col = st.selectbox(f"Select column to visualize for {filename}", 
                                                  numerical_cols, key=f"viz_{filename}")
                        if selected_col:
                            fig, ax = plt.subplots(figsize=(10, 4))
                            df = st.session_state["dataframes"][filename]
                            if len(df) > 1:
                                ax.plot(df.index, df[selected_col], marker='o')
                                ax.set_title(f"Trend of {selected_col}")
                                ax.set_xlabel("Index")
                                ax.set_ylabel(selected_col)
                                st.pyplot(fig)
        
        with tab4:  # Filter
            st.subheader("🔍 Data Filtering")
            
            for filename, df in st.session_state["dataframes"].items():
                with st.expander(f"Filter: {filename}"):
                    filters = {}
                    
                    for col in df.columns:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if pd.api.types.is_numeric_dtype(df[col]):
                                min_val = float(df[col].min())
                                max_val = float(df[col].max())
                                selected_min, selected_max = st.slider(
                                    f"Range for {col}",
                                    min_val, max_val, (min_val, max_val)
                                )
                                filters[col] = {
                                    'type': 'range',
                                    'min': selected_min,
                                    'max': selected_max
                                }
                            elif pd.api.types.is_string_dtype(df[col]):
                                unique_vals = df[col].dropna().unique()
                                selected_vals = st.multiselect(
                                    f"Values for {col}",
                                    options=unique_vals
                                )
                                filters[col] = {
                                    'type': 'categorical',
                                    'values': selected_vals
                                }
                    
                    if st.button(f"Apply Filters to {filename}"):
                        filtered_df = filter_data(df, filters)
                        st.write(f"Filtered data shape: {filtered_df.shape}")
                        st.dataframe(filtered_df, use_container_width=True)
        
        with tab5:  # Export
            st.subheader("📤 Export Analysis")
            
            for filename, analysis in st.session_state["analysis_results"].items():
                with st.expander(f"Export: {filename}"):
                    export_format = st.selectbox(
                        f"Format for {filename}",
                        ["CSV", "Excel", "JSON", "PDF Report"],
                        key=f"export_format_{filename}"
                    )
                    
                    if export_format == "CSV":
                        csv = st.session_state["dataframes"][filename].to_csv(index=False)
                        st.download_button(
                            label="Download CSV",
                            data=csv,
                            file_name=f"{filename}_analysis.csv",
                            mime="text/csv"
                        )
                    
                    elif export_format == "Excel":
                        buffer = io.BytesIO()
                        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                            st.session_state["dataframes"][filename].to_excel(writer, index=False, sheet_name='Data')
                            pd.DataFrame(analysis['stats']).T.to_excel(writer, sheet_name='Statistics')
                        st.download_button(
                            label="Download Excel",
                            data=buffer.getvalue(),
                            file_name=f"{filename}_analysis.xlsx",
                            mime="application/vnd.ms-excel"
                        )
                    
                    elif export_format == "JSON":
                        json_data = json.dumps(analysis, indent=2, default=str)
                        st.download_button(
                            label="Download JSON",
                            data=json_data,
                            file_name=f"{filename}_analysis.json",
                            mime="application/json"
                        )
                    
                    elif export_format == "PDF Report":
                        pdf_buffer = export_to_pdf(
                            analysis['ai_summary'],
                            analysis['stats'],
                            f"{filename}_report.pdf"
                        )
                        st.download_button(
                            label="Download PDF Report",
                            data=pdf_buffer.getvalue(),
                            file_name=f"{filename}_report.pdf",
                            mime="application/pdf"
                        )
        
        with tab6:  # Compare
            st.subheader("🔄 Compare Spreadsheets")
            
            if len(st.session_state["dataframes"]) >= 2:
                file_names = list(st.session_state["dataframes"].keys())
                col1, col2 = st.columns(2)
                
                with col1:
                    file1 = st.selectbox("First file", file_names, key="file1")
                with col2:
                    file2 = st.selectbox("Second file", file_names, key="file2")
                
                if file1 != file2:
                    df1 = st.session_state["dataframes"][file1]
                    df2 = st.session_state["dataframes"][file2]
                    
                    common_cols = list(set(df1.columns) & set(df2.columns))
                    if common_cols:
                        key_col = st.selectbox("Key column for comparison", common_cols)
                        
                        if st.button("Compare"):
                            comparison = compare_dataframes(df1, df2, key_col)
                            comparison_df = pd.DataFrame(comparison).T
                            
                            if not comparison_df.empty:
                                st.write("### Comparison Results")
                                st.dataframe(comparison_df, use_container_width=True)
                                
                                # Visualization
                                st.write("### Comparison Visualization")
                                fig, ax = plt.subplots(figsize=(10, 6))
                                comparison_df[['df1_mean', 'df2_mean']].plot(kind='bar', ax=ax)
                                ax.set_title("Comparison of Column Means")
                                ax.set_ylabel("Mean Value")
                                ax.legend([file1, file2])
                                st.pyplot(fig)
                            else:
                                st.info("No comparable numerical columns found")
                    else:
                        st.warning("No common columns found between the selected files")
                else:
                    st.warning("Please select different files for comparison")
            else:
                st.info("Upload at least 2 spreadsheets to enable comparison")

        with tab7:  # Chat with Data
            st.subheader("💬 Chat with Your Data")
            
            # File selection for chat
            file_names = list(st.session_state["dataframes"].keys())
            if file_names:
                selected_file = st.selectbox("Select file to chat with:", file_names, 
                                           key="chat_file_selector")
                st.session_state["current_file"] = selected_file
                
                df = st.session_state["dataframes"][selected_file]
                analysis = st.session_state["analysis_results"].get(selected_file, {})
                
                # Display file info
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Rows", df.shape[0])
                with col2:
                    st.metric("Columns", df.shape[1])
                with col3:
                    st.metric("File", selected_file)
                
                # Suggested questions
                st.write("### 💡 Suggested Questions:")
                suggested_questions = [
                    "What are the main trends in this data?",
                    "Which columns have missing values and how many?",
                    "What are the most common values in categorical columns?",
                    "Show me summary statistics for numerical columns",
                    "Are there any outliers or anomalies in the data?",
                    "What insights can you derive from this dataset?",
                    "How is the data distributed across different categories?",
                    "What correlations exist between numerical columns?"
                ]
                
                cols = st.columns(2)
                for i, question in enumerate(suggested_questions):
                    with cols[i % 2]:
                        if st.button(question, key=f"suggested_{i}"):
                            # Add to chat input
                            st.session_state.chat_input = question
                
                # Chat interface
                st.write("### 💬 Chat Interface")
                
                # Chat container
                chat_container = st.container()
                with chat_container:
                    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
                    
                    # Display chat history
                    for msg in st.session_state["chat_history"][selected_file]:
                        if msg["role"] == "user":
                            st.markdown(f'<div class="chat-bubble-user"><strong>You:</strong> {msg["content"]}</div>', 
                                      unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="chat-bubble-assistant"><strong>Assistant:</strong> {msg["content"]}</div>', 
                                      unsafe_allow_html=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Chat input
                def handle_chat_submit():
                    user_input = st.session_state.chat_input
                    if user_input and selected_file:
                        # Add user message to history
                        st.session_state["chat_history"][selected_file].append({
                            "role": "user", 
                            "content": user_input
                        })
                        
                        # Generate AI response
                        with st.spinner("🤔 Analyzing your data..."):
                            data_context = create_data_context(selected_file, df, analysis)
                            prompt = create_chatbot_prompt(
                                user_input, 
                                data_context, 
                                st.session_state["chat_history"][selected_file]
                            )
                            response = query_data_specific_question(prompt)
                        
                        # Add AI response to history
                        st.session_state["chat_history"][selected_file].append({
                            "role": "assistant", 
                            "content": response
                        })
                        
                        # Clear input
                        st.session_state.chat_input = ""
                
                # Chat input with callback
                st.text_input(
                    "Ask questions about your data:",
                    key="chat_input",
                    on_change=handle_chat_submit,
                    placeholder="e.g., What are the average values for numerical columns?"
                )
                
                # Clear chat button
                if st.button("Clear Chat History"):
                    st.session_state["chat_history"][selected_file] = []
                    st.rerun()

    else:
        # Initial state - no files processed
        st.info("👈 Upload CSV or Excel files and click 'Process Files' to begin analysis")
        
        # Show sample of supported formats
        st.subheader("Supported File Formats:")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("📄 **CSV Files**")
            st.write("Comma-separated values")
        with col2:
            st.markdown("📊 **Excel Files**")
            st.write(".xlsx, .xls formats")
        with col3:
            st.markdown("🔢 **Data Types**")
            st.write("Numerical, Categorical, Text")

if __name__ == "__main__":
    main()