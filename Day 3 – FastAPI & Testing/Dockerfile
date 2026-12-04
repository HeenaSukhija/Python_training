FROM python:3.12-slim
WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py database.py ./
COPY routers ./routers
CMD ["fastapi", "run", "main.py", "--port", "80"]