1. downloaded binary file or weaviate based on os
2. extract the file 
3. set the environment variables important
(because weaviate require these information like where to store the data and auths)

export AUTHENTICATION_APIKEY_ENABLED=false
export AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true
export PERSISTENCE_DATA_PATH=/home/lakhan/Desktop/IIT-BOMBAY/msR-D/project-work/vectordb/data

4. run the weaviate server
./weaviate --host=127.0.0.1 --port=8080 --scheme=http

coding part (ignore the warnings for now)
1.create a schema based on data
2.store data to vector db
3.check the query by keywords

Updating for sementic query
1.we need to vectorizer and inference api

export TRANSFORMERS_INFERENCE_API="http://localhost:8080"
export TRANSFORMERS_MODEL="sentence-transformers/paraphrase-MiniLM-L6-v2"  # Example pre-trained model

