#!/usr/bin/env python3
"""
API Key Configuration File for Render Deployment
Resolve API key truncation issues
"""

import os

# For Render deployment, API key should be set via environment variables
# DO NOT put real API keys in this file
OPENAI_API_KEY = ""

def setup_api_key():
    """Set API key from environment variables (Render Secret Files)"""
    # Priority 1: Check environment variables
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        print(f"✅ API key loaded from environment variables (length: {len(api_key)})")
        print(f"   Key preview: {api_key[:10]}...{api_key[-4:]}")
        return True
    
    # Priority 2: Check Render Secret Files
    secrets_dir = os.path.join("/etc/secrets")
    if os.path.exists(secrets_dir):
        try:
            # Look for .env file
            env_file = os.path.join(secrets_dir, ".env")
            if os.path.exists(env_file):
                with open(env_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            if '=' in line:
                                key, value = line.split('=', 1)
                                os.environ[key.strip()] = value.strip()
                print("✅ Loaded environment variables from Render Secret Files")
                return True
            
            # Look for individual key file
            api_key_file = os.path.join(secrets_dir, "openai_api_key")
            if os.path.exists(api_key_file):
                with open(api_key_file, 'r') as f:
                    api_key = f.read().strip()
                    os.environ["OPENAI_API_KEY"] = api_key
                print("✅ Loaded API key from Render Secret Files")
                return True
        except Exception as e:
            print(f"⚠️ Failed to read Secret Files: {e}")
    
    print("❌ No API key found in environment variables or Secret Files")
    print("Please set OPENAI_API_KEY in Render environment variables")
    return False

def verify_api_key():
    """Verify API key"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ API key not set")
        return False
    
    if not api_key.startswith("sk-"):
        print("❌ API key format is incorrect")
        return False
    
    if len(api_key) < 100:
        print("❌ API key length is too short")
        return False
    
    print("✅ API key verification passed")
    return True

if __name__ == "__main__":
    setup_api_key()
    verify_api_key()
