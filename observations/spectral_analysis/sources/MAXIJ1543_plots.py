import os
from general_tools import media_root
from comp_ratio.comp_ratio_plots import plot_comp_ratio


'''
empi fit
'''

#continuum, no lines
def resid_conti_nolines():
    os.chdir('/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/902003010_repro/analysis_tr/sp')
    Xset.restore('MAXIJ1543_empi_pilot_bestfit_nolines.xcm')
    rebinv_xrism(1,10)
    #transition lines: same style as plot_comp_ratio_MC_MAXIJ1543_empi_broken (grey, lw 0.5), complex names only,
    #tilted by 30 degrees, just above the wavelength ticks (the wavelength label is moved to the left)
    xPlot('ldata,delchi',auto_figsize=(10,5),group_names=['Resolve'],secondary_x_label_loc='left',
          plot_transi=True,transi_lines=['FeKa25abs','FeKa26abs','FeKb25abs'],
          transi_line_kwargs=dict(color='grey',lw=0.5),transi_complex_only=True,
          transi_label_kwargs=dict(ion_angle=30,label_offset=-15),
          #addcomp_colors=('blue','red'),
          legend_indiv_addcomp=True)
    plt.savefig('figures/Resolve_resid_cont_nolines_10sig.pdf')



#zoomed continuum after main complex
def resid_conti_post_maincomplex():
    os.chdir('/run/media/parrazyte/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/902003010_repro/analysis_tr/sp')
    Xset.restore('mod_frombestfit_no_redXXVI_no_satXXV_fitted.xcm')
    rebinv_xrism(1,10)
    AllData.ignore('**-6. 9.-**')

    rebinv_xrism(1,10)
    xPlot('ldata,delchi',auto_figsize=(10,5),group_names=['Resolve'],secondary_x_label_loc='left',
          legend_position='lower left',
          plot_transi=True,transi_lines=['FeKa25abs','FeKa26abs','FeKb25abs','FeKb26abs','FeKg25abs'],
          transi_line_kwargs=dict(color='grey',lw=0.5),transi_complex_only=True,
          transi_label_kwargs=dict(ion_angle=0,label_offset=0),
          legend_indiv_addcomp=True)
    #then add inset
    # axins.remove()
    fig=plt.gca().get_figure()
    ax1=fig.get_children()[1]

    #to have a nice display of the inset zoom
    ax1.set_ylim(0.019,0.8584166899073223)

    rebinv_xrism(1,3)
    axins = ax1.inset_axes(
        [0.782, 0.385, 0.21, 0.575],
        xlim=(6.94, 6.98), ylim=(1e-2, 1), xticklabels=[], yticklabels=[])
    xPlot('ldata', axes_input=[axins], plot_transi=True,transi_lines=['FeKa26abs'],group_names=[''],
          transi_line_kwargs=dict(color='grey', lw=0.5), transi_complex_only=True,
          transi_label_kwargs=dict(ion_angle=30, label_offset=-15),)
    axins.set_ylabel('')
    axins.set_xlabel('')
    axins.set_title('')
    axins.set_title('')

    #removing the secondary axis from the inset
    axins.get_children()[-2].remove()
    #removing the FeXXVI lines title from the inset
    axins.get_children()[-11].remove()

    # axins_forindic=ax1.inset_axes(
    #     [0.782, 0.385, 0.21, 0.575],
    #     xlim=(6.94, 6.98), ylim=(1e-2, 1), xticklabels=[], yticklabels=[])
    # axins.set_ylim(5e-2,3e-1)
    # axins.set_xlim(6.93,6.995)

    #adjusted ls to avoid the dashes mixing with FeXXV Kb
    inset_ind=ax1.indicate_inset_zoom(axins, edgecolor="black", alpha=0.5,ls=(0, (5, 10)),)
    inset_ind.connectors[0].set_visible(True)
    inset_ind.connectors[1].set_visible(True)
    inset_ind.connectors[2].set_visible(False)
    inset_ind.connectors[3].set_visible(False)

    axins.set_ylim(2e-2,3e-1)

    axins.set_xlim(6.93,6.995)
    axins.set_xticks([6.94,6.96,6.98])
    axins.set_xticklabels([6.94,6.96,6.98])

    axins.tick_params(
        axis='x',  # changes apply to the x-axis
        which='both',  # both major and minor ticks are affected
        bottom=True,  # ticks along the bottom edge are off
        top=False,  # ticks along the top edge are off
        labelbottom=True,
        labeltop=False,
        direction='in')
    plt.subplots_adjust(top=0.9)
    plt.savefig('figures/Resolve_resid_empi_post_maincomplex.pdf')

#add two arrows









#############
#below is outddated
#############
os.chdir(media_root+'/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/comp_plots')
plot_comp_ratio([1,2],[[1,2,3],[1,2],[1,2],[1,2],[3]],6.38,7.13,
                other_addcomps_labels=['combined','photo 1',
                                       'photo 2',
                                       'photo 3',
                                       'photo 1 em',
                                       ],
                other_addcomps_colors=['black','orange','red','pink','blue'],
                other_addcomps_alpha=[1,0.5,0.5,0.5,0.5],
                other_addcomps_type=['abs','abs','abs','abs','abs'],
                cont_addcomps_xcm='3comp1em_closersol_2-10_deabs_cont.xcm',
                other_addcomps_xcm=['3comp1em_closersol_2-10_deabs_tot.xcm','3comp1em_closersol_2-10_deabs_tot_abs1.xcm',
                          '3comp1em_closersol_2-10_deabs_tot_abs2.xcm',
                          '3comp1em_closersol_2-10_deabs_tot_abs3.xcm',
                          '3comp1em_closersol_2-10_deabs_tot.xcm',],
                ylims=[0.01,1.],figsize=(10,8),minor_locator=10,ylabel_prefix='',
                set_ener_str='thcomp',set_ener_xrism=True)


os.chdir(media_root+'/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/902003010_repro/analysis_tr/sp/comp_plots')
Xset.restore('NXB_unfrozen_lines_prep_error_forvisu.xcm')
set_ener('thcomp',xrism=True)
plot_comp_ratio([1,22],[[2,3,14,15],[4,5,6,7,8,9,16,17],[10,11],[12,13],[18,19],[20,21]],6.2,7.13,
                other_addcomps_labels=[r"main FeXXVI",
                                       r"main FeXXV",
                                       'SXVI','unknown',
                                       'red FeXXVI',
                                       'Fe satellites'],
                other_addcomps_colors=['green','blue','plum','black','red','darkturquoise'],
                ylims=[0.,1.3],figsize=(10,8),minor_locator=10,
                ylabel_prefix='MAXI J1543 region empirical model \n')


plt.savefig('mod_empi.pdf')

'''
photo errors computation
'''

os.chdir(media_root+'/crucial_SSD/Observ/BHLMXB/XRISM/MAXIJ1543-564/photo/pion')

