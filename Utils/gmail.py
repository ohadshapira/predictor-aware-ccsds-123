import smtplib
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import logging

from config import mail_subject, setup, debug

logger = logging.getLogger('my_logger')


def send_mail(subject=mail_subject, body="text", file_path=None, high_priority=False):
    sender_email = "########"
    sender_password = "########"
    recipient_email = "########"

    if file_path is not None:
        if setup == 'windows':
            file_name = str(file_path).split('\\')[-1]
        else:
            file_name = str(file_path).split('/')[-1]
        with open(file_path, "rb") as attachment:
            # Add the attachment to the message
            part = MIMEBase("application", "octet-stream")
            part.set_payload(attachment.read())
        encoders.encode_base64(part)
        part.add_header(
            "Content-Disposition",
            f"attachment; filename= {file_name}".format(file_name=file_name),
        )

    message = MIMEMultipart()
    message['Subject'] = subject
    message['From'] = sender_email
    message['To'] = recipient_email
    html_part = MIMEText(body)
    message.attach(html_part)
    if file_path is not None:
        message.attach(part)

    try:
        if not debug or high_priority:
            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
                server.login(sender_email, sender_password)
                server.sendmail(sender_email, recipient_email, message.as_string())
            logger.info('Mail sent')
    except Exception as e:
        logger.exception("Sending mail exception:{e}".format(e=e))


if __name__ == "__main__":
    send_mail()
