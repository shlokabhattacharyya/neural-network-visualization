### IMPORT LIBRARIES
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

import pygame
import numpy as np
import torch
from neural_network import DigitNeuralNetwork
from scipy.ndimage import zoom, gaussian_filter
import sys

pygame.init()


# VARIABLES
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 700
CANVAS_SIZE = 280
CANVAS_OFFSET_X = 50
CANVAS_OFFSET_Y = 120
FPS = 60

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (100, 100, 100)
DARK_GRAY = (50, 50, 50)
BLUE = (100, 150, 255)
GREEN = (50, 200, 100)
RED = (255, 100, 100)
DARK_BLUE = (50, 100, 200)


### DRAWING CANVAS
class DrawingCanvas:
    def __init__(self, x, y, size):
        self.x = x
        self.y = y
        self.size = size
        self.surface = pygame.Surface((size, size))
        self.surface.fill(WHITE)
        self.drawing = False
        self.brush_size = 10
        self.last_pos = None
        
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if self.is_inside(event.pos):
                self.drawing = True
                self.last_pos = event.pos
                self.draw_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONUP:
            self.drawing = False
            self.last_pos = None
        elif event.type == pygame.MOUSEMOTION:
            if self.drawing and self.is_inside(event.pos):
                if self.last_pos:
                    self.draw_line(self.last_pos, event.pos)
                self.last_pos = event.pos
    
    def is_inside(self, pos):
        return (self.x <= pos[0] <= self.x + self.size and 
                self.y <= pos[1] <= self.y + self.size)
    
    def draw_at(self, pos):
        local_x = pos[0] - self.x
        local_y = pos[1] - self.y
        pygame.draw.circle(self.surface, BLACK, (local_x, local_y), self.brush_size)
    
    def draw_line(self, start_pos, end_pos):
        local_start = (start_pos[0] - self.x, start_pos[1] - self.y)
        local_end = (end_pos[0] - self.x, end_pos[1] - self.y)
        pygame.draw.line(self.surface, BLACK, local_start, local_end, self.brush_size * 2)
        pygame.draw.circle(self.surface, BLACK, local_end, self.brush_size)
    
    def clear(self):
        self.surface.fill(WHITE)
    
    def preprocess_image(self, img_array):
        # threshold to binary with lower threshold to capture more detail
        img_array = (img_array > 0.2).astype(float)
        
        if img_array.sum() == 0:  # empty canvas
            return img_array
        
        # find bounding box
        rows = np.any(img_array, axis=1)
        cols = np.any(img_array, axis=0)
        
        if not rows.any() or not cols.any():
            return img_array
            
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # extract the digit with more generous padding
        padding = 2
        rmin = max(0, rmin - padding)
        rmax = min(img_array.shape[0], rmax + padding)
        cmin = max(0, cmin - padding)
        cmax = min(img_array.shape[1], cmax + padding)
        
        digit = img_array[rmin:rmax+1, cmin:cmax+1]
        
        # resize to fit in 20x20 box (MNIST style), maintaining aspect ratio
        h, w = digit.shape
        if h == 0 or w == 0:
            return np.zeros((28, 28))
            
        # calculate scale to fit in 20x20 while maintaining aspect ratio
        scale = min(20.0 / h, 20.0 / w)
        new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
        
        # resize the digit
        if new_h > 0 and new_w > 0 and h > 0 and w > 0:
            digit_resized = zoom(digit, (new_h / h, new_w / w), order=1)
        else:
            return np.zeros((28, 28))
        
        # center in 28x28 canvas
        result = np.zeros((28, 28))
        y_offset = (28 - digit_resized.shape[0]) // 2
        x_offset = (28 - digit_resized.shape[1]) // 2
        
        # ensure we don't go out of bounds
        y_end = min(28, y_offset + digit_resized.shape[0])
        x_end = min(28, x_offset + digit_resized.shape[1])
        digit_h = y_end - y_offset
        digit_w = x_end - x_offset
        
        result[y_offset:y_end, x_offset:x_end] = digit_resized[:digit_h, :digit_w]
        
        # apply slight smoothing to reduce noise and make edges softer (more like MNIST)
        from scipy.ndimage import gaussian_filter
        result = gaussian_filter(result, sigma=0.5)
        
        return result
    
    def get_image_array(self):
        """convert canvas to 28x28 grayscale array with proper preprocessing"""
        arr = pygame.surfarray.array3d(self.surface)
        arr = arr[:, :, 0]  # Take one channel
        
        # invert (white background -> black, black pen -> white)
        arr = 255 - arr
        
        # downsample to 28x28
        arr = zoom(arr, (28/self.size, 28/self.size), order=1)
        arr = arr.T  # transpose to correct orientation
        arr = arr / 255.0
        
        # apply preprocessing
        arr = self.preprocess_image(arr)
        
        return arr
    
    def render(self, screen):
        screen.blit(self.surface, (self.x, self.y))
        pygame.draw.rect(screen, BLACK, (self.x, self.y, self.size, self.size), 2)

class NetworkVisualizer:
    def __init__(self, x, y, width, height, layer_sizes):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.layer_sizes = layer_sizes
        self.activations = [np.zeros(size) for size in layer_sizes]
        self.layer_positions = []
        self.neuron_radius = 8
        
        # calculate positions for each layer
        layer_spacing = width // (len(layer_sizes) + 1)
        for i, size in enumerate(layer_sizes):
            x_pos = x + layer_spacing * (i + 1)
            display_count = min(size, 20)
            self.layer_positions.append({
                'x': x_pos,
                'display_count': display_count,
                'indices': np.linspace(0, size - 1, display_count, dtype=int)
            })
    
    def update_activations(self, activations):
        self.activations = activations
    
    def render(self, screen, font):
        # draw connections
        for i in range(len(self.layer_positions) - 1):
            curr_layer = self.layer_positions[i]
            next_layer = self.layer_positions[i + 1]
            
            # draw connections from ALL displayed neurons to sample of next layer
            for curr_idx in range(curr_layer['display_count']):
                curr_y = self.y + self.height // (curr_layer['display_count'] + 1) * (curr_idx + 1)
                
                # connect to multiple neurons in next layer
                for next_idx in range(min(8, next_layer['display_count'])):
                    next_y = self.y + self.height // (next_layer['display_count'] + 1) * (next_idx + 1)
                    
                    # get activation strength for line opacity
                    curr_activation = abs(self.activations[i][curr_layer['indices'][curr_idx]])
                    alpha = min(255, int(100 + 155 * curr_activation))
                    
                    line_color = (200 - alpha // 4, 200 - alpha // 4, 200 - alpha // 4)
                    pygame.draw.line(screen, line_color, 
                                   (curr_layer['x'], curr_y),
                                   (next_layer['x'], next_y), 1)
        
        # draw neurons
        for layer_idx, layer_pos in enumerate(self.layer_positions):
            display_count = layer_pos['display_count']
            indices = layer_pos['indices']
            
            for i, orig_idx in enumerate(indices):
                y_pos = self.y + self.height // (display_count + 1) * (i + 1)
                
                activation = self.activations[layer_idx][orig_idx]
                
                # enhanced color scheme
                if activation > 0:
                    intensity = min(255, int(255 * min(1.0, activation)))
                    color = (255 - intensity // 3, 255 - intensity // 2, 255 - intensity // 4)
                else:
                    color = GRAY
                
                pygame.draw.circle(screen, color, (layer_pos['x'], y_pos), self.neuron_radius)
                pygame.draw.circle(screen, BLACK, (layer_pos['x'], y_pos), self.neuron_radius, 1)
        
        # draw layer labels
        labels = ['Input\n(784)', 'Hidden\n(256)', 'Hidden\n(128)', 'Hidden\n(64)', 'Output\n(10)']
        for i, (layer_pos, label) in enumerate(zip(self.layer_positions, labels)):
            lines = label.split('\n')
            text = font.render(lines[0], True, BLACK)
            text2 = font.render(lines[1], True, DARK_GRAY)
            # center both lines
            screen.blit(text, (layer_pos['x'] - text.get_width()//2, self.y - 50))
            screen.blit(text2, (layer_pos['x'] - text2.get_width()//2, self.y - 28))

class PredictionDisplay:
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.predictions = np.zeros(10)
        self.predicted_digit = -1
        self.confidence = 0.0
        self.has_content = False
    
    def update_predictions(self, predictions, has_content=False):
        if has_content:
            self.predictions = predictions
            self.predicted_digit = np.argmax(predictions)
            self.confidence = predictions[self.predicted_digit]
            self.has_content = True
        else:
            # reset to zeros when no content
            self.predictions = np.zeros(10)
            self.predicted_digit = -1
            self.confidence = 0.0
            self.has_content = False
    
    def render(self, screen, font, large_font):
        # title
        title = font.render("Predictions", True, BLACK)
        screen.blit(title, (self.x, self.y - 30))
        
        bar_height = (self.height - 50) // 10
        max_bar_width = self.width - 80
        
        for i in range(10):
            y_pos = self.y + i * bar_height + 5
            
            # draw digit label
            label = font.render(str(i), True, BLACK)
            screen.blit(label, (self.x, y_pos + bar_height//2 - 10))
            
            # draw bar
            bar_width = int(self.predictions[i] * max_bar_width)
            bar_rect = pygame.Rect(self.x + 30, y_pos + 5, bar_width, bar_height - 10)
            
            # enhanced colors
            if i == self.predicted_digit:
                color = GREEN if self.confidence > 0.5 else (255, 200, 100)
            else:
                color = DARK_BLUE
            
            pygame.draw.rect(screen, color, bar_rect)
            pygame.draw.rect(screen, BLACK, (self.x + 30, y_pos + 5, max_bar_width, bar_height - 10), 1)
            
            # draw percentage
            pct_text = font.render(f"{self.predictions[i]*100:.1f}%", True, BLACK)
            screen.blit(pct_text, (self.x + max_bar_width + 40, y_pos + bar_height//2 - 10))

def main():
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Neural Network Digit Recognizer")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 24)
    title_font = pygame.font.Font(None, 48)
    large_font = pygame.font.Font(None, 72)
    
    # load neural network
    device = torch.device('cpu')
    model = DigitNeuralNetwork().to(device)
    
    try:
        model.load_state_dict(torch.load('mnist_model.pth', map_location=device, weights_only=True))
        print("Loaded pre-trained model successfully!")
    except FileNotFoundError:
        print("Pre-trained model not found. Run train_model.py first!")
        print("Creating untrained model for visualization demo...")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Creating untrained model for visualization demo...")
    
    model.eval()
    
    # create components
    canvas = DrawingCanvas(CANVAS_OFFSET_X, CANVAS_OFFSET_Y, CANVAS_SIZE)
    network_viz = NetworkVisualizer(400, 150, 450, 500, [784, 256, 128, 64, 10])
    prediction_display = PredictionDisplay(900, 150, 250, 500)
    
    # buttons
    clear_button_rect = pygame.Rect(CANVAS_OFFSET_X, CANVAS_OFFSET_Y + CANVAS_SIZE + 20, 120, 40)
    
    running = True
    print("Application started!")
    print("Draw digits on the canvas to see real-time predictions")
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if clear_button_rect.collidepoint(event.pos):
                    canvas.clear()
            
            canvas.handle_event(event)
        
        # get image and make prediction
        img_array = canvas.get_image_array()
        img_tensor = torch.FloatTensor(img_array).view(1, 1, 28, 28).to(device)
        
        # apply MNIST normalization
        img_tensor = (img_tensor - 0.1307) / 0.3081
        
        with torch.no_grad():
            # get activations from each layer
            x = img_tensor.reshape(-1, 784)
            activations = [x.numpy()[0]]
            
            # forward pass through each layer
            x = model.fc1(x)
            x = model.bn1(x)
            x = torch.relu(x)
            x = model.dropout1(x)
            activations.append(x.numpy()[0])
            
            x = model.fc2(x)
            x = model.bn2(x)
            x = torch.relu(x)
            x = model.dropout2(x)
            activations.append(x.numpy()[0])
            
            x = model.fc3(x)
            x = torch.relu(x)
            x = model.dropout3(x)
            activations.append(x.numpy()[0])
            
            x = model.fc4(x)
            activations.append(x.numpy()[0])
            
            # get predictions
            predictions = torch.softmax(x, dim=1).numpy()[0]
        
        # check if canvas has content
        has_content = img_array.sum() > 0.1
        
        network_viz.update_activations(activations)
        prediction_display.update_predictions(predictions, has_content)
        
        # render
        screen.fill(WHITE)
        
        # title with gradient effect
        title_text = title_font.render("Neural Network Digit Recognizer", True, BLACK)
        screen.blit(title_text, (WINDOW_WIDTH//2 - title_text.get_width()//2, 15))
        
        # large prediction display in bottom left (only show if there's actual drawing)
        if prediction_display.has_content and prediction_display.confidence > 0.2:
            pred_text = large_font.render(str(prediction_display.predicted_digit), True, GREEN)
            conf_text = font.render(f"{prediction_display.confidence*100:.1f}% confident", True, GREEN)
            screen.blit(pred_text, (20, WINDOW_HEIGHT - 80))
            screen.blit(conf_text, (20, WINDOW_HEIGHT - 30))
        
        # render components
        canvas.render(screen)
        network_viz.render(screen, font)
        prediction_display.render(screen, font, large_font)
        
        # clear button
        pygame.draw.rect(screen, RED, clear_button_rect)
        pygame.draw.rect(screen, BLACK, clear_button_rect, 2)
        clear_text = font.render("Clear", True, WHITE)
        screen.blit(clear_text, (clear_button_rect.x + 35, clear_button_rect.y + 10))
        
        # instructions
        instr_text = font.render("Draw a digit (0-9) with your mouse", True, DARK_GRAY)
        tip_text = font.render("Tip: Draw large, bold strokes in the center", True, LIGHT_GRAY)
        screen.blit(instr_text, (CANVAS_OFFSET_X, CANVAS_OFFSET_Y + CANVAS_SIZE + 70))
        screen.blit(tip_text, (CANVAS_OFFSET_X, CANVAS_OFFSET_Y + CANVAS_SIZE + 95))
        
        pygame.display.flip()
        clock.tick(FPS)
    
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()