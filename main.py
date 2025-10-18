import numpy as np
import cv2 as cv
import sys

main_window = 'FPI Video Processing'
kernel_trackbar = 'Kernel size'
brightness_trackbar = 'Brilho'
contrast_trackbar = 'Contraste'

out = None
recording = False

toggle_keys = {
    'p': False, # Preto e branco
    'g': False, # Filtro Gaussiano
    'c': False, # Canny
    's': False, # Sobel
    'n': False, # Negativo
    't': False, # Resize
    'r': False, # Rotate
    'h': False, # Horizontal flip
    'v': False, # Vertical flip
}

class Video:
    def __init__(self, frame: cv.typing.MatLike):
        h, w, _ = frame.shape
        self.height = h
        self.width = w
        self.center = ((self.width - 1) / 2.0, (self.height - 1) / 2.0)
        self.rotation = 0
        self.scaling_factor = 1
        self.flip = None
        self.recording = False
        self.out = None
    
    def set_dimensions(self, height: int, width: int):
        """Atribui dimensões ao vídeo.

        Args:
            height (int): altura do frame
            width (int): largura do frame
        """        
        self.height = height
        self.width = width

    def record(self, frame: cv.typing.MatLike):
        """Realiza a gravação dos frames.

        Args:
            frame (cv.typing.MatLike): imagem do frame atual
        """        
        if not self.recording:
            fourcc = cv.VideoWriter_fourcc(*'XVID')
            self.out = cv.VideoWriter('video_gravado.avi', fourcc, 20.0, (frame.shape[1], frame.shape[0]))
            self.recording = True
            print("Iniciou gravação")
        else:
            self.recording = False
            self.out.release()
            self.out = None
            print("Finalizou gravação")

    def write(self, frame: cv.typing.MatLike):
        """Realiza a escrita dos frames de gravação.

        Args:
            frame (cv.typing.MatLike): imagem do frame atual
        """        
        if self.recording and self.out is not None:
            if len(frame.shape) == 2:  # Se for grayscale
                frame = cv.cvtColor(frame, cv.COLOR_GRAY2BGR)

            self.out.write(frame)

def on_trackbar_odd(value: int, trackbar: str, window: str):
    """Callback para modificações nas trackbars, arredondando as seleções para valores ímpares mais próximos.

    Args:
        value (int): valor selecionado na trackbar
        trackbar (str): nome da trackbar
        window (str): nome da janela principal
    """    
    if value % 2 == 0:
        value += 1 # Arredonda para número ímpar
        cv.setTrackbarPos(trackbar, window, value)

def on_trackbar():
    """Callback para modificações nas trackbars, arredondando as seleções para valores ímpares mais próximos.

    Args:
        value (int): valor selecionado na trackbar
        trackbar (str): nome da trackbar
        window (str): nome da janela principal
    """    
    pass

def gaussian_blur(frame: cv.typing.MatLike, trackbar: str, window: str) -> cv.typing.MatLike:
    """Aplica um filtro Gaussiano para um kernel de tamanho determinado por uma trackbar.

    Args:
        frame (cv.typing.MatLike): imagem do frame atual
        trackbar (str): nome da trackbar para o tamanho do kernel
        window (str): nome da janela principal

    Returns:
        cv.typing.MatLike: frame resultante com filtro Gaussiano aplicado
    """    

    kernel_dim = cv.getTrackbarPos(trackbar, window) # Obtém valor da trackbar do Kernel
    frame = cv.GaussianBlur(frame,(kernel_dim, kernel_dim),0)

    return frame

def linear_operations(frame: cv.typing.MatLike, alpha_trackbar: str, beta_trackbar: str, window: str) -> cv.typing.MatLike:
    """Realiza operações lineares sobre uma imagem a partir dos valores de trackbars.

    Args:
        frame (cv.typing.MatLike): imagem do frame atual
        alpha_trackbar (str): nome da trackbar para o parâmetro Alpha
        beta_trackbar (str): nome da trackbar para o parâmetro Beta
        window (str): nome da janela principal

    Returns:
        cv.typing.MatLike: frame com operações aplicadas a todos os pixels da imagem
    """    
    alpha = cv.getTrackbarPos(alpha_trackbar, window)
    alpha_f = alpha / 100.0   # Mapeia entre [0.0, 2.0]
    beta = cv.getTrackbarPos(beta_trackbar, window)
    cv.convertScaleAbs(frame, frame, alpha_f, beta)
    
    return frame

def image_negative(frame: cv.typing.MatLike) -> cv.typing.MatLike:
    """Computa o negativo de uma imagem

    Args:
        frame (cv.typing.MatLike): imagem do frame atual.

    Returns:
        cv.typing.MatLike: negativo da imagem.
    """    
    cv.convertScaleAbs(frame, frame, -1, 255)
    return frame

def apply_transformations(frame: cv.typing.MatLike, video: Video) -> cv.typing.MatLike:
    """Pipeline de transformações sobre cada frame do vídeo.

    Args:
        frame (MatLike): frame do vídeo obtido pelo cv2
        video (Video): objeto da classe Video

    Returns:
        MatLike: frame após a aplicação das transformações.
    """    
    # Redimensionamento
    frame = cv.resize(frame, None, fx=video.scaling_factor, fy=video.scaling_factor, interpolation=cv.INTER_AREA)
    
    # Rotação
    r_matrix = cv.getRotationMatrix2D((video.width // 2, video.height // 2), video.rotation, 1.0)
    frame = cv.warpAffine(frame,r_matrix,(video.width,video.height))
    
    # Espelhamento
    if video.flip is not None:
        cv.flip(frame, video.flip, frame)
        print(video.flip)

    return frame

def apply_effects(frame: cv.typing.MatLike, toggle_keys: dict, video: Video) -> cv.typing.MatLike:
    """Aplica efeitos a partir de teclas pressionadas.

    Args:
        frame (cv.typing.MatLike): imagem do frame atual
        toggle_keys (dict): dicionário que mapeia o estado booleano atual da tecla
        video (Video): objeto da classe Video

    Returns:
        cv.typing.MatLike: imagem resultante com os efeitos aplicados ao frame
    """    
    # Preto e branco
    if toggle_keys['p']:
        frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Filtro gaussiano
    if toggle_keys['g']:
        frame = gaussian_blur(frame, kernel_trackbar, main_window)

    # Filtro Canny
    if toggle_keys['c']:
        frame = cv.Canny(frame, 100, 100)

    # Filtro Sobel
    if toggle_keys['s'] and toggle_keys['p']:
        frame = cv.Sobel(frame, cv.CV_8U, 1, 0)

    # Negativo
    if toggle_keys['n']:
        frame = image_negative(frame)

    # Redimensionamento (metade)
    if toggle_keys['t']:
        h = int(video.height * 0.5)
        w = int(video.width * 0.5)
        if h > 0 and w > 0:
            video.set_dimensions(h, w)
            cv.resizeWindow(main_window, w, h)
        video.scaling_factor = video.scaling_factor * 0.5
        toggle_keys['t'] = False

    # Rotação (90 graus)
    if toggle_keys['r']:
        video.rotation = (video.rotation + 90) % 360
        
        toggle_keys['r'] = False

    # Espelhamento
    if toggle_keys['h'] and toggle_keys['v']:
        video.flip = -1  # ambos
    elif toggle_keys['h']:
        video.flip = 1   # horizontal
    elif toggle_keys['v']:
        video.flip = 0   # vertical
    else:
        video.flip = None   # nenhum flip
    
    # Operações lineares alpha e beta
    frame = linear_operations(
        frame,
        contrast_trackbar, 
        brightness_trackbar, 
        main_window
    )

    return frame

def main(camera_idx):
    
    # Cria a janela principal
    cv.namedWindow(main_window, cv.WINDOW_NORMAL)
    cv.resizeWindow(main_window, 480, 640)

    # Configura a trackbar para kernel gaussiano
    kernel_default = 1
    kernel_max_value = 99
    cv.createTrackbar(kernel_trackbar,
                      main_window, 
                      kernel_default, 
                      kernel_max_value, 
                      lambda v: on_trackbar_odd(v, kernel_trackbar, main_window))
    
    # Configura a trackbar de brilho
    brightness_default = 0
    brightness_max_value = 100
    cv.createTrackbar(brightness_trackbar,
                      main_window, 
                      brightness_default, 
                      brightness_max_value, 
                      on_trackbar)

    # Configura a trackbar de contraste
    contrast_default = 100
    contrast_max_value = 200
    cv.createTrackbar(contrast_trackbar,
                      main_window, 
                      contrast_default, 
                      contrast_max_value, 
                      on_trackbar)

    # Abre a captura de vídeo
    cap = cv.VideoCapture(camera_idx)

    # Verifica se a câmera abriu corretamente; se não, encerra.
    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    ret, frame = cap.read()
    video = Video(frame)

    # Loop de captura da câmera
    while True:
        ret, frame = cap.read()

        frame = apply_transformations(frame, video)
    
        # Verifica se o frame é válido
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break
        
        # Obtém uma tecla pressionada
        key = cv.waitKey(1) & 0xFF
        if key == 27:  # ESC
            exit()

        # Verifica o input de teclas para aplicação de transformações e efeitos
        for k in toggle_keys.keys():
            if key == ord(k):
                toggle_keys[k] = not toggle_keys[k] # toggle_keys
        frame = apply_effects(frame, toggle_keys, video)

        # Gravação
        if key == ord('y'):
            video.record(frame)

        video.write(frame)

        # Exibe o frame resultante
        cv.imshow(main_window, frame)

    cap.release() # Finaliza a captura
    cv.destroyAllWindows()

if __name__ == '__main__':
    if len(sys.argv) == 2:
        cam_idx = int(sys.argv[1])
        main(cam_idx)
        
    else:
        print("Uso: python main.py <cam_idx>")