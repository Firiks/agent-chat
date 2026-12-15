-- runs once on first start of the db container; gives Langfuse its own database
CREATE DATABASE langfuse;
GRANT ALL PRIVILEGES ON DATABASE langfuse TO agentchat;
\c langfuse
GRANT ALL ON SCHEMA public TO agentchat;
