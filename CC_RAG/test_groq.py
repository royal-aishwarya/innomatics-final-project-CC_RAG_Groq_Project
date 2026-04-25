import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
key = os.getenv('GROQ_API_KEY')
print('Key found:', key)

if not key or key == 'your_groq_api_key_here':
    print('ERROR: API key is missing or not set in .env file')
else:
    try:
        client = Groq(api_key=key)
        r = client.chat.completions.create(
            model='llama3-8b-8192',
            max_tokens=20,
            messages=[{'role':'user','content':'say hello'}]
        )
        print('SUCCESS:', r.choices[0].message.content)
    except Exception as e:
        print('ERROR:', e)