#!/usr/bin/env python3
"""
API Key Debug Script
For diagnosing API key issues in Render environment
"""

import os
import sys

def check_api_key():
    """Check the status of API key"""
    print("🔍 API Key Diagnostic Tool")
    print("=" * 50)
    
    # Get API key
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("❌ OPENAI_API_KEY environment variable not set")
        print("\nSolutions:")
        print("1. Set environment variable in Render console")
        print("2. Variable name: OPENAI_API_KEY")
        print("3. Variable value: Your OpenAI API key")
        return False
    
    print(f"✅ Found API key (length: {len(api_key)})")
    
    # Check key format
    if not api_key.startswith("sk-"):
        print("❌ API key format error")
        print("   Correct format should start with 'sk-'")
        print(f"   Current key: {api_key[:10]}...")
        return False
    
    print("✅ API key format correct")
    
    # Check key length
    if len(api_key) < 20:
        print("❌ API key length insufficient")
        print(f"   Current length: {len(api_key)}")
        print("   Normal length should be between 50-100 characters")
        return False
    
    print("✅ API key length normal")
    
    # Check if contains special characters
    if "\\" in api_key or '"' in api_key or "'" in api_key:
        print("⚠️  API key contains special characters, may cause parsing issues")
        print("   Recommend resetting environment variable, avoid special characters")
    
    # Show first and last few characters of key
    print(f"   Key preview: {api_key[:10]}...{api_key[-4:]}")
    
    # Check environment variable settings
    print("\n📋 Environment Variable Information:")
    print(f"   Variable name: OPENAI_API_KEY")
    print(f"   Variable value length: {len(api_key)}")
    print(f"   Variable value type: {type(api_key)}")
    
    # Check for extra spaces or newlines
    stripped_key = api_key.strip()
    if stripped_key != api_key:
        print("⚠️  API key contains leading or trailing spaces")
        print("   Recommend resetting environment variable, remove spaces")
    
    return True

def test_openai_connection():
    """Test OpenAI connection"""
    print("\n🧪 Testing OpenAI connection...")
    
    try:
        import openai
        from openai import OpenAI
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ Cannot test: API key not set")
            return False
        
        client = OpenAI(api_key=api_key)
        
        # Try a simple API call
        response = client.models.list()
        print("✅ OpenAI connection test successful")
        return True
        
    except Exception as e:
        print(f"❌ OpenAI connection test failed: {e}")
        return False

def main():
    """Main function"""
    print("🚀 StartingAPIAPI key diagnosis...")
    
    # CheckAPIAPI key
    key_valid = check_api_key()
    
    if key_valid:
        # Test connection
        test_openai_connection()
    
    print("\n" + "=" * 50)
    print("📝 Diagnosis completed")
    
    if not key_valid:
        print("\n🔧 Fix suggestions:")
        print("1. LoginRenderconsole")
        print("2. Go to your service settings")
        print("3. in theEnvironment Variablesadd in the:")
        print("   - Key: OPENAI_API_KEY")
        print("   - Value: your completeOpenAI APIAPI key")
        print("4. redeploy the service")
    
    return key_valid

if __name__ == "__main__":
    main() 