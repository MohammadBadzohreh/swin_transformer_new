import sys
sys.path.append("..")
import torch
from torch import nn
from torch import optim
import torchvision.transforms as transforms
from torchvision.transforms import RandomErasing
import time
import os

# convolution patch embedding
from Tensorized_components.tcl_patch_embedding import PatchEmbedding as Patch_Embedding      
from Tensorized_components.w_msa_w_o_b_sign import WindowMSA     
from Tensorized_components.sh_wmsa_w_o_b_sign import ShiftedWindowMSA     
from Tensorized_components.patch_merging import TensorizedPatchMerging  
from Tensorized_Layers.TCL import TCL as TCL_CHANGED   
from Tensorized_Layers.TRL import TRL   
from Utils.Accuracy_measures import topk_accuracy
from Utils.TinyImageNet_loader import get_tinyimagenet_dataloaders
from Utils.Num_parameter import count_parameters

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# === Stochastic Depth / DropPath ===
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.size(0),) + (1,) * (x.dim() - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor

class SwinBlockBase(nn.Module):
    def __init__(self, w_msa, sw_msa, tcls, embed_shape, drop_prob, dropout):
        super().__init__()
        # tcls: list of four TCL modules
        self.norm1 = nn.LayerNorm(embed_shape)
        self.norm2 = nn.LayerNorm(embed_shape)
        self.norm3 = nn.LayerNorm(embed_shape)
        self.norm4 = nn.LayerNorm(embed_shape)
        self.dropout = nn.Dropout(dropout)

        self.w_msa = w_msa
        self.sw_msa = sw_msa
        self.tcl1, self.tcl2, self.tcl3, self.tcl4 = tcls
        self.gelu = nn.GELU()

        # DropPath layers
        self.drop_path1 = DropPath(drop_prob)
        self.drop_path2 = DropPath(drop_prob)
        self.drop_path3 = DropPath(drop_prob)
        self.drop_path4 = DropPath(drop_prob)

    def forward(self, x):
        # 1) Window MSA + DropPath + Residual
        res = x
        x = self.dropout(self.w_msa(self.norm1(x)))
        x = res + self.drop_path1(x)
        
        # 2) TCL + GELU + DropPath + Residual
        res = x
        x = self.tcl1(self.norm2(x))
        x = self.gelu(x)
        x = self.tcl2(x)
        x = res + self.drop_path2(x)

        # 3) Shifted Window MSA + DropPath + Residual
        res = x
        x = self.dropout(self.sw_msa(self.norm3(x)))
        x = res + self.drop_path3(x)

        # 4) TCL + GELU + DropPath + Residual
        res = x
        x = self.tcl3(self.norm4(x))
        x = self.gelu(x)
        x = self.tcl4(x)
        x = res + self.drop_path4(x)

        return x

# Concrete block types inherit from base to keep original structure
class SwinBlock1(SwinBlockBase):
    def __init__(self, w_msa, sw_msa, tcl1, tcl2, tcl3, tcl4, embed_shape, drop_prob=0.1, dropout=0):
        super().__init__(w_msa, sw_msa, [tcl1, tcl2, tcl3, tcl4], embed_shape, drop_prob, dropout)

class SwinBlock2(SwinBlockBase):
    def __init__(self, w_msa, sw_msa, tcl1, tcl2, tcl3, tcl4, embed_shape, drop_prob=0.1, dropout=0):
        super().__init__(w_msa, sw_msa, [tcl1, tcl2, tcl3, tcl4], embed_shape, drop_prob, dropout)

class SwinBlock3(SwinBlockBase):
    def __init__(self, w_msa, sw_msa, tcl1, tcl2, tcl3, tcl4, embed_shape, drop_prob=0.1, dropout=0):
        super().__init__(w_msa, sw_msa, [tcl1, tcl2, tcl3, tcl4], embed_shape, drop_prob, dropout)

class SwinBlock4(SwinBlockBase):
    def __init__(self, w_msa, sw_msa, tcl1, tcl2, tcl3, tcl4, embed_shape, drop_prob=0.1, dropout=0):
        super().__init__(w_msa, sw_msa, [tcl1, tcl2, tcl3, tcl4], embed_shape, drop_prob, dropout)

class SwinTransformer(nn.Module):
    def __init__(self,
                 img_size=224,
                 patch_size=4,
                 in_chans=3,
                 embed_shape=(4,4,12),
                 bias=True,
                 dropout=0,
                 device="cuda",
                 drop_path_rate=0.1):
        super().__init__()
        self.device = device

        # patch embedding
        self.patch_embedding = Patch_Embedding(
            input_size=(16,3,224,224),
            patch_size=patch_size,
            embed_dim=embed_shape,
            bias=bias,
            device=device,
            ignore_modes=(0,1,2)
        )

        # position embedding
        self.pos_embedding = nn.Parameter(
            torch.randn(1, 56, 56, *embed_shape, device=device), requires_grad=True)

        # derive drop path schedule if needed
        # here we use constant drop_path_rate

        # block1
        self.w_msa_1 = WindowMSA(7, embed_shape, embed_shape, (1,2,3), device)
        self.sw_msa_1 = ShiftedWindowMSA(7, embed_shape, embed_shape, (1,2,3), device)
        self.tcl_1    = TCL_CHANGED((16,56,56,*embed_shape), (4,4,48), (0,1,2), bias, device)
        self.tcl_1_2  = TCL_CHANGED((16,56,56,4,4,48), (4,4,12), (0,1,2), bias, device)
        self.tcl_1_3  = TCL_CHANGED((16,56,56,*embed_shape), (4,4,48), (0,1,2), bias, device)
        self.tcl_1_4  = TCL_CHANGED((16,56,56,4,4,48), (4,4,12), (0,1,2), bias, device)
        self.block1_list = nn.ModuleList([
            SwinBlock1(self.w_msa_1, self.sw_msa_1,
                       self.tcl_1, self.tcl_1_2, self.tcl_1_3, self.tcl_1_4,
                       embed_shape, drop_path_rate, dropout)
            for _ in range(2)
        ])

        # block2
        self.patch_merging_1 = TensorizedPatchMerging(
            (16,56,56,*embed_shape), embed_shape, (4,4,24), bias, (0,1,2), device)
        self.w_msa_2 = WindowMSA(7, (4,4,24), (4,4,24), (1,2,6), device)
        self.sw_msa_2 = ShiftedWindowMSA(7, (4,4,24), (4,4,24), (1,2,6), device)
        self.tcl_2    = TCL_CHANGED((16,28,28,4,4,24), (4,4,96), (0,1,2), bias, device)
        self.tcl_2_2  = TCL_CHANGED((16,28,28,4,4,96), (4,4,24), (0,1,2), bias, device)
        self.tcl_2_3  = TCL_CHANGED((16,28,28,4,4,24), (4,4,96), (0,1,2), bias, device)
        self.tcl_2_4  = TCL_CHANGED((16,28,28,4,4,96), (4,4,24), (0,1,2), bias, device)
        self.block2_list = nn.ModuleList([
            SwinBlock2(self.w_msa_2, self.sw_msa_2,
                       self.tcl_2, self.tcl_2_2, self.tcl_2_3, self.tcl_2_4,
                       (4,4,24), drop_path_rate, dropout)
            for _ in range(2)
        ])

        # block3
        self.patch_merging_2 = TensorizedPatchMerging(
            (16,28,28,4,4,24), (4,4,24), (4,4,48), bias, (0,1,2), device)
        self.w_msa_3 = WindowMSA(7, (4,4,48), (4,4,48), (2,1,12), device)
        self.sw_msa_3 = ShiftedWindowMSA(7, (4,4,48), (4,4,48), (2,1,12), device)
        self.tcl_3    = TCL_CHANGED((16,14,14,4,4,48), (4,4,192), (0,1,2), bias, device)
        self.tcl_3_2  = TCL_CHANGED((16,14,14,4,4,192), (4,4,48), (0,1,2), bias, device)
        self.tcl_3_3  = TCL_CHANGED((16,14,14,4,4,48), (4,4,192), (0,1,2), bias, device)
        self.tcl_3_4  = TCL_CHANGED((16,14,14,4,4,192), (4,4,48), (0,1,2), bias, device)
        self.block3_list = nn.ModuleList([
            SwinBlock3(self.w_msa_3, self.sw_msa_3,
                       self.tcl_3, self.tcl_3_2, self.tcl_3_3, self.tcl_3_4,
                       (4,4,48), drop_path_rate, dropout)
            for _ in range(18)
        ])

        # block4
        self.patch_merging_3 = TensorizedPatchMerging(
            (16,14,14,4,4,48), (4,4,48), (4,4,96), bias, (0,1,2), device)
        self.w_msa_4 = WindowMSA(7, (4,4,96), (4,4,96), (2,1,24), device)
        self.sw_msa_4 = ShiftedWindowMSA(7, (4,4,96), (4,4,96), (2,1,24), device)
        self.tcl_4    = TCL_CHANGED((16,7,7,4,4,96), (4,4,384), (0,1,2), bias, device)
        self.tcl_4_2  = TCL_CHANGED((16,7,7,4,4,384), (4,4,96), (0,1,2), bias, device)
        self.tcl_4_3  = TCL_CHANGED((16,7,7,4,4,96), (4,4,384), (0,1,2), bias, device)
        self.tcl_4_4  = TCL_CHANGED((16,7,7,4,4,384), (4,4,96), (0,1,2), bias, device)
        self.block4_list = nn.ModuleList([
            SwinBlock4(self.w_msa_4, self.sw_msa_4,
                       self.tcl_4, self.tcl_4_2, self.tcl_4_3, self.tcl_4_4,
                       (4,4,96), drop_path_rate, dropout)
            for _ in range(2)
        ])

        # classifier
        self.classifier = TRL((16,4,4,96), (200,), (4,4,96,200), (0,), bias, device)

    def forward(self, x):
        x = self.patch_embedding(x)
        x = x + self.pos_embedding
        for blk in self.block1_list:
            x = blk(x)
        x = self.patch_merging_1(x)
        for blk in self.block2_list:
            x = blk(x)
        x = self.patch_merging_2(x)
        for blk in self.block3_list:
            x = blk(x)
        x = self.patch_merging_3(x)
        for blk in self.block4_list:
            x = blk(x)
        x = x.mean(dim=(1,2))
        return self.classifier(x)

# === Training setup ===
# device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device is set to : {device}')

# hyperparams
TEST_ID = 'Test_ID000205'
batch_size = 16
n_epoch =400 
image_size = 224

# model
model = SwinTransformer(img_size=image_size,
                        patch_size=4,
                        in_chans=3,
                        embed_shape=(4,4,12),
                        bias=True,
                        device=device,
                        drop_path_rate=0.1).to(device)

# transforms
tiny_transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.Resize((image_size, image_size)),
    transforms.RandomCrop(image_size, padding=5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3))
])

tiny_transform_val = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

tiny_transform_test = tiny_transform_val

train_loader, val_loader, test_loader = get_tinyimagenet_dataloaders(
    data_dir='../datasets',
    transform_train=tiny_transform_train,
    transform_val=tiny_transform_val,
    transform_test=tiny_transform_test,
    batch_size=batch_size,
    image_size=image_size
)

# params count
num_parameters = count_parameters(model)
print(f'This Model has {num_parameters} parameters')

# loss, optimizer, scheduler
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=n_epoch, eta_min=1e-6)

# results dirs
result_dir = os.path.join('../results', TEST_ID)
result_subdir = os.path.join(result_dir, 'accuracy_stats')
model_subdir = os.path.join(result_dir, 'model_stats')
os.makedirs(result_subdir, exist_ok=True)
os.makedirs(model_subdir, exist_ok=True)









# Define train and test functions (use examples)
def train_epoch(loader, epoch):
    model.train()

    start_time = time.time()
    running_loss = 0.0
    correct = {1:0.0, 2:0.0, 3:0.0, 4:0.0, 5:0.0} # set the initial correct count for top1-to-top5 accuracy

    for i, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
    
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        accuracies = topk_accuracy(outputs, targets, topk=(1, 2, 3, 4, 5))
        for k in accuracies:
            correct[k] += accuracies[k]['correct']
        # print(f'batch{i} done!')

    elapsed_time = time.time() - start_time
    top1_acc, top2_acc, top3_acc, top4_acc, top5_acc = [(correct[k]/len(loader.dataset)) for k in correct]
    avg_loss = running_loss / len(loader.dataset)

    report_train = f'Train epoch {epoch}: top1={top1_acc}%, top2={top2_acc}%, top3={top3_acc}%, top4={top4_acc}%, top5={top5_acc}%, loss={avg_loss}, time={elapsed_time}s'
    print(report_train)

    return report_train

def test_epoch(loader, epoch):
    model.eval()

    start_time = time.time()
    running_loss = 0.0
    correct = {1:0.0, 2:0.0, 3:0.0, 4:0.0, 5:0.0} # set the initial correct count for top1-to-top5 accuracy

    for _, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item()
        accuracies = topk_accuracy(outputs, targets, topk=(1, 2, 3, 4, 5))
        for k in accuracies:
            correct[k] += accuracies[k]['correct']

    elapsed_time = time.time() - start_time
    top1_acc, top2_acc, top3_acc, top4_acc, top5_acc = [(correct[k]/len(loader.dataset)) for k in correct]
    avg_loss = running_loss / len(loader.dataset)

    report_test = f'Test epoch {epoch}: top1={top1_acc}%, top2={top2_acc}%, top3={top3_acc}%, top4={top4_acc}%, top5={top5_acc}%, loss={avg_loss}, time={elapsed_time}s'
    print(report_test)

    return report_test

# Set up the directories to save the results
result_dir = os.path.join('../results', TEST_ID)
result_subdir = os.path.join(result_dir, 'accuracy_stats')
model_subdir = os.path.join(result_dir, 'model_stats')

os.makedirs(result_subdir, exist_ok=True)
os.makedirs(model_subdir, exist_ok=True)

with open(os.path.join(result_dir, 'model_stats', 'model_info.txt'), 'a') as f:
    f.write(f'total number of parameters:\n{num_parameters}')

# Train from Scratch - Just Train
print(f'Training for {len(range(n_epoch))} epochs\n')
for epoch in range(0+1,n_epoch+1):
    report_train = train_epoch(train_loader, epoch)
    # report_test = test_epoch(test_loader, epoch)

    report = report_train + '\n' #+ report_test + '\n\n'
    if epoch % 5 == 0:
        model_path = os.path.join(result_dir, 'model_stats', f'Model_epoch_{epoch}.pth')
        torch.save(model.state_dict(), model_path)
    with open(os.path.join(result_dir, 'accuracy_stats', 'report_train.txt'), 'a') as f:
        f.write(report)