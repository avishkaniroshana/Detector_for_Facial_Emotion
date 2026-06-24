import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from model import EmotionCNN

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
COLORS   = [(0,0,255),(128,0,128),(255,165,0),(0,255,0),(255,0,0),(0,255,255),(200,200,200)]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = EmotionCNN().to(device)
model.load_state_dict(torch.load('emotion_model.pth', map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        pil_img  = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        tensor   = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            probs     = F.softmax(model(tensor), dim=1)[0]
            emotion_i = probs.argmax().item()
            confidence = probs[emotion_i].item()

        label = f"{EMOTIONS[emotion_i]}  {confidence:.0%}"
        color = COLORS[emotion_i]

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Emotion Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()