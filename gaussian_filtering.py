import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def gaussian_kernel(size, sigma):
    kernel = cv.getGaussianKernel(size, sigma)
    kernel = np.outer(kernel, kernel)  # Create 2D Gaussian kernel
    return kernel

def gaussian_filtering(kernel_size, sigma_value):
    img = cv.imread('face.jpg')  

    fig = plt.figure(figsize=(10, 5))  # Optional: better layout
    plt.subplot(121)
    kernel = gaussian_kernel(kernel_size, sigma_value)
    plt.imshow(kernel, cmap='gray')  # Added cmap for clearer visualization
    plt.title('2D Gaussian Kernel')
    
    # Adding 3-D plot of Gaussian filter
    ax = fig.add_subplot(122, projection='3d')
    x = np.arange(0, kernel_size, 1)
    y = np.arange(0, kernel_size, 1)

    # perform mesh grid
    X, Y = np.meshgrid(x, y)
    ax.plot_surface(X, Y, kernel, cmap='viridis')  
    ax.set_title('3D Gaussian Surface')

    plt.show()

if __name__ == '__main__':
    # Try changing the values around and see what happens
    kernel_size = 200 # window/ kernel size
    sigma_value = 220   # when you make the sigma value zero it sends the sigma to the default value based on the kernel size 

    gaussian_filtering(kernel_size, sigma_value)
