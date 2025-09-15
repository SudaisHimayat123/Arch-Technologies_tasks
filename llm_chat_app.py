
import streamlit as st
import requests
import json
from datetime import datetime
from typing import Dict, List, Optional
import time

# Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama2"

class OllamaClient:
    """Client for communicating with Ollama API"""

    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url

    def get_available_models(self) -> List[str]:
        """Get list of available models from Ollama"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models_data = response.json()
                return [model['name'] for model in models_data.get('models', [])]
            return []
        except requests.exceptions.RequestException:
            return []

    def generate_response(self, model: str, prompt: str, stream: bool = False) -> Optional[str]:
        """Send query to Ollama and get response"""
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": stream
            }

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                if stream:
                    # Handle streaming response
                    full_response = ""
                    for line in response.iter_lines():
                        if line:
                            try:
                                json_response = json.loads(line.decode('utf-8'))
                                if 'response' in json_response:
                                    full_response += json_response['response']
                                if json_response.get('done', False):
                                    break
                            except json.JSONDecodeError:
                                continue
                    return full_response
                else:
                    # Handle non-streaming response
                    return response.json().get('response', '')
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
                return None

        except requests.exceptions.RequestException as e:
            st.error(f"Connection error: {str(e)}")
            return None

    def check_connection(self) -> bool:
        """Check if Ollama is running and accessible"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []

    if 'ollama_client' not in st.session_state:
        st.session_state.ollama_client = OllamaClient()

    if 'selected_model' not in st.session_state:
        st.session_state.selected_model = DEFAULT_MODEL

def display_conversation_history():
    """Display the conversation history in the sidebar"""
    st.sidebar.header("Chat History")

    if st.session_state.conversation_history:
        for i, entry in enumerate(reversed(st.session_state.conversation_history)):
            with st.sidebar.expander(f"Q{len(st.session_state.conversation_history)-i}: {entry['question'][:30]}..."):
                st.write(f"**Question:** {entry['question']}")
                st.write(f"**Answer:** {entry['answer']}")
                st.write(f"**Time:** {entry['timestamp']}")
    else:
        st.sidebar.write("No conversation history yet.")

    # Reset button
    if st.sidebar.button("Clear History", type="secondary"):
        st.session_state.conversation_history = []
        st.rerun()

def main():
    """Main Streamlit application"""

    # Page configuration
    st.set_page_config(
        page_title="LLM Chat Interface",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Initialize session state
    initialize_session_state()

    # Main title
    st.title("🤖 Local LLM Chat Interface by Sudais Himayat")
    st.markdown("*Powered by Ollama - Running in Jupyter*")

    # Sidebar for configuration and history
    with st.sidebar:
        st.header("Configuration")

        # Check Ollama connection
        client = st.session_state.ollama_client
        is_connected = client.check_connection()

        if is_connected:
            st.success("Ollama is connected")

            # Get available models
            available_models = client.get_available_models()

            if available_models:
                selected_model = st.selectbox(
                    "Select Model:",
                    options=available_models,
                    index=0 if DEFAULT_MODEL not in available_models else available_models.index(DEFAULT_MODEL)
                )
                st.session_state.selected_model = selected_model
                st.info(f"Using model: **{selected_model}**")
            else:
                st.warning("No models found. Please install a model using ollama pull <model-name>")
                st.session_state.selected_model = DEFAULT_MODEL
        else:
            st.error("Cannot connect to Ollama")
            st.markdown("""
            **Please ensure:**
            1. Ollama is installed
            2. Ollama service is running
            3. API is accessible at http://localhost:11434

            **Start Ollama:**
            ```bash
            ollama serve
            ```
            """)

    # Display conversation history in sidebar
    display_conversation_history()

    # Main chat interface
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Ask your question:")

        # Text input for user query
        user_query = st.text_area(
            "Enter your message:",
            height=100,
            placeholder="Type your question here..."
        )

        # Submit button
        submit_button = st.button("Send", type="primary", disabled=not is_connected)

        # Process user input
        if submit_button and user_query.strip():
            if not is_connected:
                st.error("Please ensure Ollama is running and try again.")
            else:
                with st.spinner("Thinking..."):
                    # Generate response
                    response = client.generate_response(
                        model=st.session_state.selected_model,
                        prompt=user_query
                    )

                    if response:
                        # Display response
                        st.subheader("Response:")
                        st.markdown(response)

                        # Add to conversation history
                        st.session_state.conversation_history.append({
                            'question': user_query,
                            'answer': response,
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'model': st.session_state.selected_model
                        })

                        # Clear the input (by rerunning the app)
                        st.rerun()
                    else:
                        st.error("Failed to get response from the model. Please try again.")

        elif submit_button and not user_query.strip():
            st.warning("Please enter a question before submitting.")

    with col2:
        st.subheader("Usage Tips")
        st.markdown("""
        **Getting Started:**
        1. Make sure Ollama is running
        2. Select your preferred model
        3. Type your question
        4. Click 'Send'

        **Running in Jupyter:**
        - App runs in separate browser tab
        - Use terminal for Ollama commands
        - Refresh page if connection issues
        """)

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Built with Streamlit | Powered by Ollama | Running in Jupyter"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
