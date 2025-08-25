#!/usr/bin/env python3
"""
Environment Variable Configuration Script
Supports reading configuration from .env files or Render Secret Files
"""

import os
import sys
from pathlib import Path

def load_env_from_file(file_path):
    """Load environment variables from file"""
    if not os.path.exists(file_path):
        return False
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    if '=' in line:
                        key, value = line.split('=', 1)
                        os.environ[key.strip()] = value.strip()
        return True
    except Exception as e:
        print(f"❌ Failed to read environment variable file: {e}")
        return False

def load_secrets_from_render():
    """Load configuration from Render Secret Files"""
    secrets_dir = Path("/etc/secrets")
    if not secrets_dir.exists():
        return False
    
    try:
        # Find .env file
        env_file = secrets_dir / ".env"
        if env_file.exists():
            return load_env_from_file(env_file)
        
        # Find other configuration files
        for secret_file in secrets_dir.glob("*"):
            if secret_file.is_file():
                print(f"📁 Found Secret file: {secret_file.name}")
                # Set environment variables based on filename
                if secret_file.name == "openai_api_key":
                    with open(secret_file, 'r') as f:
                        os.environ["OPENAI_API_KEY"] = f.read().strip()
                elif secret_file.name == "secret_key":
                    with open(secret_file, 'r') as f:
                        os.environ["SECRET_KEY"] = f.read().strip()
        
        return True
    except Exception as e:
        print(f"❌ Failed to read Render Secret Files: {e}")
        return False

def setup_environment():
    """Setup environment variables"""
    print("🔧 Configuring environment variables...")
    
    # Priority 1: Check if environment variables are already set
    if os.getenv("OPENAI_API_KEY"):
        print("✅ Environment variables already set")
        return True
    
    # Priority 2: Try to load from Render Secret Files
    if load_secrets_from_render():
        print("✅ Successfully loaded configuration from Render Secret Files")
        return True
    
    # Priority 3: Try to load from local .env files
    env_files = [".env", ".env.local", ".env.production"]
    for env_file in env_files:
        if load_env_from_file(env_file):
            print(f"✅ Successfully loaded configuration from {env_file}")
            return True
    
    # Priority 4: Try to load from .env file in application root directory
    app_root = Path(__file__).parent
    env_file = app_root / ".env"
    if load_env_from_file(env_file):
        print(f"✅ Successfully loaded configuration from .env file in application root directory")
        return True
    
    print("❌ No environment variable configuration found")
    return False

def create_env_template():
    """Create .env template file"""
    template_content = """# OpenAI API Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Application Configuration
FLASK_ENV=production
FLASK_DEBUG=false

# Security Configuration
SECRET_KEY=your_secret_key_here

# Port Configuration
PORT=10000
"""
    
    try:
        with open(".env.template", 'w', encoding='utf-8') as f:
            f.write(template_content)
        print("✅ Successfully created .env.template file")
        print("📝 Please copy this file to .env and fill in your actual configuration")
    except Exception as e:
        print(f"❌ Failed to create template file: {e}")

def main():
    """Main function"""
    print("🚀 Environment Variable Configuration Tool")
    print("=" * 50)
    
    # Setup environment variables
    if setup_environment():
        print("\n✅ Environment variable configuration completed")
        
        # Show current configuration status
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            print(f"🔑 API Key: {'*' * 10}{api_key[-4:] if len(api_key) > 4 else '****'}")
        else:
            print("❌ API key not set")
        
        secret_key = os.getenv("SECRET_KEY")
        if secret_key:
            print(f"🔐 Secret Key: {'*' * 10}{secret_key[-4:] if len(secret_key) > 4 else '****'}")
        else:
            print("⚠️  Secret key not set")
    else:
        print("\n❌ Environment variable configuration failed")
        print("\n🔧 Solutions:")
        print("1. Add Secret Files in Render console")
        print("2. Create .env file and set OPENAI_API_KEY")
        print("3. Set environment variables")
        
        # Create template file
        create_env_template()

if __name__ == "__main__":
    main() 