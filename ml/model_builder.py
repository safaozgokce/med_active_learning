import torch
from torch import nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: hangi kanalların daha önemli olduğunu öğrenir"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.squeeze(x).view(b, c)
        w = self.excitation(w).view(b, c, 1, 1)
        return x * w


class ResidualBlock(nn.Module):
    """Artık bağlantılı blok: giriş + çıkış toplanır, gradyan akışını güçlendirir"""
    def __init__(self, in_ch, out_ch, dropout_rate=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock(out_ch)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(dropout_rate)

        # kanal sayısı değişirse 1x1 conv ile boyut eşitle
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv(x)
        out = self.se(out)
        out = self.relu(out + residual)  # skip connection
        out = self.dropout(out)
        return out


class PneumoniaCNN(nn.Module):

    def __init__(self, in_channels=1, num_classes=2, dropout_rate=0.5):
        super().__init__()

        self.dropout_rate = dropout_rate

        # Giriş katmanı: ilk özellik çıkarımı
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        # 4 adet artık bağlantılı blok (giderek artan filtre sayısı)
        self.layer1 = ResidualBlock(32, 64, dropout_rate=0.1)
        self.pool1 = nn.MaxPool2d(2)

        self.layer2 = ResidualBlock(64, 128, dropout_rate=0.15)
        self.pool2 = nn.MaxPool2d(2)

        self.layer3 = ResidualBlock(128, 256, dropout_rate=0.2)
        self.pool3 = nn.MaxPool2d(2)

        self.layer4 = ResidualBlock(256, 512, dropout_rate=0.25)

        # Global ortalama havuzlama: tüm uzamsal bilgiyi tek vektöre sıkıştırır
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Sınıflandırıcı
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.6),
            nn.Linear(64, num_classes),
        )

        # Ağırlık başlatma
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = self.layer4(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)