"""Generate evidence-bound PNG/SVG/PDF and GIF from saved toy samples only."""
import argparse,csv,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation,PillowWriter
import numpy as np
import torch
from model import Config,Policy,cost

# Palette adapted from CCFA's reproducible plotting recipes; standalone fallback
# keeps the delivered experiment portable outside this machine.
try:
    sys.path.insert(0,str(Path.home()/'.codex/skills/ccf-visual-composer/resources/python'))
    from ccfa_plot_recipes import PALETTES
    COLORS=PALETTES['ccfa']
except ImportError:COLORS=['#1F6F8B','#D2673D','#6657A8','#2A9D8F']
METHODS=['distribution','task','joint']
LABELS={'distribution':'Distribution only','task':'Task only','joint':'MFI + task'}
MC={'distribution':COLORS[0],'task':COLORS[1],'joint':COLORS[3]}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':11,'axes.titleweight':'bold',
 'text.color':'#243645','axes.labelcolor':'#243645','axes.edgecolor':'#B6C0C9',
 'xtick.color':'#667380','ytick.color':'#667380','axes.spines.top':False,'axes.spines.right':False,
 'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})

def save(fig,out,name):
    for ext in ['png','svg','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--results',default='results');parser.add_argument('--no-gif',action='store_true')
    args=parser.parse_args();root=(HERE/args.results).resolve()
    if not root.is_relative_to(HERE):parser.error('results must be inside toy/')
    meta=json.loads((root/'experiment.json').read_text());cfg=Config(**meta['config']);seeds=meta['seeds']
    if meta['status']!='complete':parser.error('Training is not complete')
    out=root/'figures';out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with (root/'metrics.csv').open()as f:rows=list(csv.DictReader(f))
    for row in rows:
        for k in row:
            if k not in ['phase','scenario','method']and row[k]!='':row[k]=float(row[k])
    samples={s:np.load(root/f'seed_{s}'/'samples.npz')for s in seeds}
    axis=np.linspace(-1.2,1.2,220);xx,yy=np.meshgrid(axis,axis);grid=np.stack([xx,yy],-1)
    density=sum(np.exp(-((grid-np.array(c))**2).sum(-1)/(2*cfg.target_std**2))/(6*np.pi*cfg.target_std**2)for c in cfg.centers)
    costs={s:cost(torch.tensor(grid,dtype=torch.float32),cfg,s).numpy()for s in cfg.scenarios}
    steps=[0,cfg.adaptation_steps//4,cfg.adaptation_steps//2,cfg.adaptation_steps]
    warm=[0,cfg.warmup_steps//4,cfg.warmup_steps//2,cfg.warmup_steps]
    def row_for(seed,phase,method,scenario,step):return next(r for r in rows if r['seed']==seed and r['phase']==phase and r['method']==method and r['scenario']==scenario and r['step']==step)
    def background(ax,scenario=None):
        if scenario is None:
            ax.contourf(xx,yy,density,levels=np.linspace(0,density.max(),15),cmap='YlOrRd',alpha=.45)
            ax.contour(xx,yy,density,levels=[.1,.5,1,2,3,4],colors='#BC776C',linewidths=.6,alpha=.8)
        else:
            z=costs[scenario];ax.contourf(xx,yy,z,levels=np.linspace(0,1.5,16),cmap='Greens_r',alpha=.22,extend='max')
            ax.contour(xx,yy,z,levels=[.045,.06,.085,.12,.18,.26,.36,.5,.7,.9,1.2],colors='#3D4E4C',linewidths=.6,alpha=.72)
        for i,c in enumerate(cfg.centers):
            ax.add_patch(Circle(c,cfg.valid_radius,fill=False,ls='--',lw=.9,color='#7D8A99',alpha=.9))
        ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),aspect='equal',xticks=[-1,0,1],yticks=[-1,0,1])
        ax.tick_params(labelsize=8,length=2)
    def dots(ax,a,color='#D87964'):
        # A deterministic subset for readability; all 4096 samples determine metrics.
        a=a.reshape(-1,2)[::4]
        return ax.scatter(a[:,0],a[:,1],s=5,c=color,alpha=.35,linewidths=0,rasterized=True,zorder=4)
    def metrics_note(ax,r):
        ax.text(.025,.025,f"Modes {int(r['mode_coverage'])}/3  ·  Valid {100*r['valid_fraction']:.1f}%",transform=ax.transAxes,fontsize=8,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2},zorder=6)

    # Expressivity: one predetermined seed plus target density, full fitting timeline.
    s=seeds[0];fig,axes=plt.subplots(1,5,figsize=(15.2,3.9))
    background(axes[0]);axes[0].set_title('Target distribution',fontsize=12)
    for ax,step in zip(axes[1:],warm):
        background(ax);dots(ax,samples[s][f'warmup__equal__distribution__{step}'],COLORS[0])
        metrics_note(ax,row_for(s,'warmup','distribution','equal',step));ax.set_title(f'Step {step:,}',fontsize=12)
    for ax in axes:ax.set_xlabel('Action x')
    axes[0].set_ylabel('Action y')
    fig.suptitle('One-step generation learns a multimodal target',x=.055,ha='left',fontsize=18,y=1.02)
    warm_outside=max(row_for(s,'warmup','distribution','equal',step)['outside_view_fraction']for step in warm)
    fig.text(.055,.005,f'Fixed condition · seed {s} chosen in advance · one forward · Ktrain = Keval = {cfg.k}\nContours: target density; dashed circles: accepted regions. 1,024 / 4,096 samples shown. Max. outside axes: {100*warm_outside:.1f}%.',fontsize=9,color='#667380')
    fig.subplots_adjust(left=.055,right=.99,bottom=.23,top=.83,wspace=.15)
    save(fig,out,'01_distribution_learning')

    # Main reference-style grids, every seed retained (no visual cherry-picking).
    for scenario in cfg.scenarios:
        for s in seeds:
            fig,axes=plt.subplots(3,4,figsize=(12.8,9.6))
            for i,method in enumerate(METHODS):
                for j,step in enumerate(steps):
                    ax=axes[i,j];background(ax,scenario);dots(ax,samples[s][f'adaptation__{scenario}__{method}__{step}'])
                    r=row_for(s,'adaptation',method,scenario,step);metrics_note(ax,r)
                    if i==0:ax.set_title('Common start'if step==0 else f'+{step:,} updates',fontsize=12,pad=9)
                    if j==0:ax.set_ylabel('Action y',fontsize=10)
                    if i==2:ax.set_xlabel('Action x',fontsize=10)
                axes[i,0].text(-.62,.5,LABELS[method].replace(' ','\n',1),transform=axes[i,0].transAxes,
                               ha='center',va='center',fontsize=12,fontweight='bold',color=MC[method])
            title='Equal-quality solutions'if scenario=='equal'else 'Unequal-quality solutions'
            fig.suptitle(f'{title}: mode retention during task optimization',x=.12,ha='left',fontsize=17,y=.986)
            fig.text(.12,.942,f'Seed {s} · all rows start from the same MFI checkpoint · Ktrain = Keval = {cfg.k}',fontsize=11,color='#667380')
            maxoutside=max(r['outside_view_fraction']for r in rows if r['phase']=='adaptation'and r['scenario']==scenario and r['seed']==s and r['step']in steps)
            fig.text(.12,.018,'Contours: analytical task cost (lower is better). Dots: generated actions. Dashed circles: accepted neighborhoods.\n'
                     f'Coverage requires ≥2% of all samples inside a neighborhood. Max. samples outside displayed axes: {100*maxoutside:.2f}%.',fontsize=9,color='#667380')
            fig.subplots_adjust(left=.17,right=.99,top=.885,bottom=.08,wspace=.12,hspace=.19)
            save(fig,out,f'02_{scenario}_evolution_seed{s}')

    # Aggregates show training-seed variability, not within-sample confidence intervals.
    fig,axes=plt.subplots(2,3,figsize=(14,7.4))
    for i,scenario in enumerate(cfg.scenarios):
        for j,(metric,label)in enumerate([('mode_coverage','Covered valid modes'),('valid_fraction','Valid sample fraction'),('mean_cost','Mean task cost ↓')]):
            ax=axes[i,j]
            for method in METHODS:
                data=[r for r in rows if r['phase']=='adaptation'and r['scenario']==scenario and r['method']==method]
                times=sorted(set(r['step']for r in data));v=np.array([[next(r[metric]for r in data if r['seed']==s and r['step']==t)for t in times]for s in seeds])
                mean=v.mean(0);std=v.std(0,ddof=1)if len(seeds)>1 else np.zeros_like(mean)
                for sv in v:ax.plot(times,sv,color=MC[method],lw=.65,alpha=.23)
                lower=np.maximum(0,mean-std);upper=mean+std
                if metric=='mode_coverage':upper=np.minimum(3,upper)
                if metric=='valid_fraction':upper=np.minimum(1,upper)
                ax.plot(times,mean,color=MC[method],lw=2,label=LABELS[method]);ax.fill_between(times,lower,upper,color=MC[method],alpha=.10)
            ax.set_xlabel('Updates after common checkpoint');ax.set_ylabel(label);ax.grid(axis='y',alpha=.15)
            ax.set_title(('Equal minima'if scenario=='equal'else 'Unequal minima')+'  /  '+label,fontsize=11)
            if metric=='mode_coverage':ax.set_ylim(-.1,3.25);ax.set_yticks([0,1,2,3])
            if metric=='valid_fraction':ax.set_ylim(0,1.07)
    axes[0,0].legend(frameon=False,fontsize=9,loc='lower left')
    fig.suptitle('Mode coverage, feasibility and optimization quality',x=.075,ha='left',fontsize=18,y=.985)
    fig.text(.075,.01,f'{len(seeds)} independent training seeds · bold: mean; shaded: ±1 sample standard deviation; thin: individual seeds.\nShading is clipped at the natural metric boundaries. A single preferred mode can be optimal for the task-only objective.',fontsize=9,color='#667380')
    fig.subplots_adjust(left=.075,right=.98,top=.89,bottom=.13,wspace=.25,hspace=.42)
    save(fig,out,'03_metrics_all_seeds')

    # 3-D reference density only: sample heights are zero, never estimated policy density.
    s=seeds[0];fig=plt.figure(figsize=(12.8,4.6))
    for j,(method,title)in enumerate(zip(METHODS,['Distribution only','Task only','MFI + task'])):
        ax=fig.add_subplot(1,3,j+1,projection='3d')
        ax.plot_surface(xx[::3,::3],yy[::3,::3],density[::3,::3],cmap='OrRd',alpha=.30,linewidth=0,antialiased=True)
        a=samples[s][f'adaptation__equal__{method}__{cfg.adaptation_steps}'].reshape(-1,2)[::4]
        ax.scatter(a[:,0],a[:,1],np.zeros(len(a)),c=MC[method],s=5,alpha=.45,depthshade=False)
        ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),zlim=(0,density.max()*1.12),xlabel='Action x',ylabel='Action y',zlabel='Reference density')
        ax.set_title(title,color=MC[method],fontsize=12,pad=12);ax.view_init(elev=29,azim=-63);ax.tick_params(labelsize=8)
    fig.suptitle('Generated samples on the action plane',fontsize=18,x=.06,ha='left',y=.99)
    fig.text(.06,.02,'Equal-minima task, seed 0. Orange surface is the same target density in all panels, NOT the learned policy density.\nColored samples are plotted at z=0; use the 2-D panels and quantitative metrics to assess mode coverage.',fontsize=9,color='#667380')
    fig.subplots_adjust(left=.02,right=.96,top=.80,bottom=.15,wspace=.05)
    save(fig,out,'04_reference_density_3d')

    if not args.no_gif:
        s=seeds[0];model=Policy(cfg);weights=torch.load(root/f'seed_{s}'/'snapshot_weights.pt',map_location='cpu',weights_only=True)
        noise=torch.tensor(samples[s]['noise']);fig,axes=plt.subplots(1,3,figsize=(10.6,4.5));artists=[]
        for ax,method in zip(axes,METHODS):background(ax,'equal');ax.set_title(LABELS[method],color=MC[method]);artists.append(dots(ax,np.zeros((1024,2))))
        title=fig.suptitle('Actual saved checkpoints · common MFI initialization',fontsize=13,y=.94)
        fig.text(.055,.035,'One-step generated samples · Ktrain = Keval = 8 · no interpolated / fabricated training frames',fontsize=9,color='#667380')
        fig.subplots_adjust(top=.82,bottom=.16,wspace=.2,left=.055,right=.98)
        def update(frame):
            step=steps[frame]
            for method,artist in zip(METHODS,artists):
                model.load_state_dict(weights[f'adaptation__equal__{method}__{step}'])
                with torch.no_grad():a=model.sample(noise).numpy().reshape(-1,2)[::4]
                artist.set_offsets(a)
            title.set_text(f'Equal-quality solutions · +{step:,} updates · seed {s}')
            return artists+[title]
        animation=FuncAnimation(fig,update,frames=len(steps),interval=1600,blit=False)
        animation.save(out/'05_training_evolution.gif',writer=PillowWriter(fps=.65),dpi=130);plt.close(fig)
    print('Figures saved to',out)

if __name__=='__main__':main()
