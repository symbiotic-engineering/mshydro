# Colors from https://lospec.com/palette-list/colorblind-16
colors = {
    "pure_black": "#000000",
    "dark_gray": "#252525",
    "medium_gray": "#676767",
    "pure_white": "#ffffff",
    "midnight_navy": "#171723",
    "deep_teal": "#004949",
    "cyan_teal": "#009999",
    "bright_green": "#22cf22",
    "deep_purple": "#490092",
    "royal_blue": "#006ddb",
    "lavender": "#b66dff",
    "hot_pink": "#ff6db6",
    "crimson_red": "#920000",
    "burnt_orange": "#8f4e00",
    "vivid_orange": "#db6d00",
    "soft_yellow": "#ffdf4d",
    "mid_green" : "#117a35",
    "blue" : "#0072B2",
    "orange" : "#E69F00",
    "green" : "#009E73" 
}

marker_list = ['o', 's', 'D', '^', 'v', '<', '>', 'x', 'h', 'p', '*']

color_list = [colors["deep_purple"],
              colors["crimson_red"],
              colors["mid_green"], 
              colors["vivid_orange"],
              colors["royal_blue"],               
              colors["deep_teal"],
              colors["lavender"],
              colors["burnt_orange"],
              colors["cyan_teal"],
              colors["hot_pink"],
              colors["bright_green"]]

plot_info_per_method = {'BEM':{'marker':'o','color':colors['midnight_navy']},
                        'NMS':{'marker':'s','color':colors['vivid_orange']},
                        'IMS':{'marker':'D','color':colors['royal_blue']},
                        'PAA':{'marker':'^','color':colors['bright_green']},
                        'NMS+PWA':{'marker':'v','color':colors['cyan_teal']},
                        'NMS+IDCA':{'marker':'<','color':colors['burnt_orange']},
                        'NMS+IDCA (LU)':{'marker':'<','color':colors['burnt_orange']},
                        'NMS+IDCA (GMRES)':{'marker':'h','color':colors['blue']},
                        'NMS+MBEA':{'marker':'>','color':colors['lavender']},
                        'NMS+MBEA ($N_\mathrm{b}=2$)':{'marker':'>','color':colors['lavender']},
                        'NMS+MBEA ($N_\mathrm{b}=3$)':{'marker':'>','color':colors['green']},
                        'NMS+MBEA+IDCA':{'marker':'*','color':colors['hot_pink']},
                        'UA':{'marker':'p','color':colors['crimson_red']}
                        }

