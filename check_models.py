import boto3
import os
from dotenv import load_dotenv

load_dotenv("../backend.env")

def check_available_models():
    print("\n🔍 Checking Available Bedrock Models (Excluding Claude)...")
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    
    if not access_key or not secret_key:
        print("❌ AWS Credentials not found in backend.env")
        return

    try:
        session = boto3.Session(
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="us-east-1"
        )
        bedrock = session.client('bedrock')
        
        print("   Attempting to list foundation models...")
        response = bedrock.list_foundation_models()
        
        print("\n   ✅ Available Non-Claude Models:")
        found_any = False
        for model in response['modelSummaries']:
            model_id = model['modelId']
            model_name = model.get('modelName', 'Unknown')
            provider = model.get('providerName', 'Unknown')
            status = model.get('modelLifecycle', {}).get('status', 'UNKNOWN')
            
            # Filter out Anthropic models and show only ACTIVE ones
            if "anthropic" not in model_id.lower() and status == 'ACTIVE':
                print(f"      - [{provider}] {model_name}")
                print(f"        ID: {model_id}")
                found_any = True
                
        if not found_any:
            print("      (No non-Claude models found or accessible)")

    except Exception as e:
        print(f"   ❌ Error listing models: {str(e)}")

if __name__ == "__main__":
    check_available_models()
