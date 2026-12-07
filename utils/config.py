from torchvision import datasets


BASE_PATH = './data'
SAVE_PATH = './checkpoints'

DATA_CONFIG = {
    'cifar10': {'cls': datasets.CIFAR10, 'path': f'{BASE_PATH}/cifar10', 'num_classes': 10,
                'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2023, 0.1994, 0.2010], 'size': 32, 'padding': 4},
    'cifar10c': {'cls': datasets.CIFAR10, 'path': f'{BASE_PATH}/CIFAR-10-C', 'num_classes': 10,
                'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2023, 0.1994, 0.2010], 'size': 32, 'padding': 4},
    'cifar10p': {'cls': datasets.CIFAR10, 'path': f'{BASE_PATH}/CIFAR-10-P', 'num_classes': 10,
                'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2023, 0.1994, 0.2010], 'size': 32, 'padding': 4},
    'cifar100': {'cls': datasets.CIFAR100, 'path': f'{BASE_PATH}/cifar100', 'num_classes': 100,
                 'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2023, 0.1994, 0.2010], 'size': 32, 'padding': 4},
    'tinyimagenet': {'cls': datasets.ImageFolder, 'path': f'{BASE_PATH}/tiny-imagenet-200', 'num_classes': 200,
                     'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225], 'size': 64, 'padding': 8},
    'imagenet1k': {'cls': datasets.ImageFolder, 'path': f'{BASE_PATH}/ImageNet', 'num_classes': 1000,
                   'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225], 'size': 224}
}