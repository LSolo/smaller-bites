# Multi-stage build for Smaller Bites

# Stage 1: Backend
FROM python:3.11-slim AS backend
WORKDIR /app/server
COPY consumer-ui/server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY consumer-ui/server/ .
COPY bites/ /app/bites/
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# Stage 2: Frontend builder
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY consumer-ui/frontend/package*.json ./
RUN npm ci
COPY consumer-ui/frontend/ .
RUN npm run build

# Stage 3: Production (nginx serving frontend + proxy to backend)
FROM nginx:alpine AS production
COPY --from=frontend-builder /app/frontend/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
