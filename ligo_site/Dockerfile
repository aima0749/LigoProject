FROM nginx:1.27-alpine
# Railway provides $PORT; the nginx image fills it into the template at start-up
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY . /usr/share/nginx/html
